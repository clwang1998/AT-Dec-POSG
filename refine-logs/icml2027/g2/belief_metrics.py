"""G2 development-only evaluation of teammates' rank-count marginals.

Pure computation; this module does not load data, weights or a simulator.
Pass already generated dev predictions and the separately collected labels.
The split marker makes accidental use explicit; callers must enforce isolation.
"""
from __future__ import annotations

from collections import Counter
from math import comb

import numpy as np


SCHEMA = "g2-rank-marginal-calibration-v1"
DEV_SPLIT = "generated-dev-only"
RANKS = (*range(3, 15), 17, 20, 30)
RANK_CAP = np.array([4] * 13 + [1, 1], dtype=np.int64)
SEATS = ("landlord_up", "landlord_down")
CLASSES = np.arange(5, dtype=np.int64)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _counts(data, shape, name):
    a = np.asarray(data)
    _require(a.shape == shape and a.dtype.kind in "iu", f"{name}: wrong shape or noninteger dtype")
    _require(np.all(a >= 0) and np.all(a <= 54), f"{name}: invalid count")
    return a.astype(np.int64, copy=False)


def public_context(view):
    """Extract baseline context from a common32 record, with no private access.

    Returns (unseen_counts[15], teammate_size, remaining_public_bottom[15]).
    The snapshot seat order for historical and common32 fixed-role play is
    landlord, landlord_up, landlord_down.
    """
    _require(view.seat in SEATS and len(view.remaining) == 3, "need a farmer's fixed-role snapshot")
    unseen, bottom = Counter(view.unseen), Counter(view.bottom)
    _require(set(unseen) <= set(RANKS) and set(bottom) <= set(RANKS), "unknown rank")
    partner_index = 2 if view.seat == SEATS[0] else 1
    return tuple(unseen[r] for r in RANKS), int(view.remaining[partner_index]), tuple(bottom[r] for r in RANKS)


def public_rank_baseline(unseen_counts, teammate_sizes, public_bottom_counts):
    """Uniform residual-card-allocation rank marginals, strictly public.

    Reserve the currently undiscarded, previously disclosed bottom cards for
    the landlord. Uniformly draw the teammate's public hand size from the
    remaining unknown card copies. Rank r has a hypergeometric marginal:
      P(Y_r=k) = choose(K_r,k) choose(M-K_r,T-k) / choose(M,T).
    Here K_r is the rank's residual count, M is the residual pool size,
    and T is the teammate's hand size. This is a transparent no-history
    baseline, not the game posterior after conditioning on strategic actions.

    Returns `(probabilities, public_support, unseen_only_support)`; masks
    have the same [N,15,5] shape and contain only booleans.
    """
    a = np.asarray(unseen_counts)
    _require(a.ndim == 2 and a.shape[1] == len(RANKS) and len(a) > 0,
             "unseen_counts must be nonempty [N,15]")
    n = len(a)
    unseen = _counts(a, (n, len(RANKS)), "unseen_counts")
    reserve = _counts(public_bottom_counts, unseen.shape, "public_bottom_counts")
    sizes = _counts(teammate_sizes, (n,), "teammate_sizes")
    _require(np.all(unseen <= RANK_CAP), "unseen counts exceed the canonical deck")
    _require(np.all(reserve <= unseen) and np.all(reserve.sum(axis=1) <= 3),
             "public bottom reserve exceeds unseen pool or three cards")
    _require(np.all((sizes > 0) & (sizes <= 17)), "wrong teammate size for a live farmer decision")
    residual = unseen - reserve
    totals = residual.sum(axis=1)
    _require(np.all(sizes <= totals), "teammate size exceeds the residual pool")
    _require(np.all((unseen.sum(axis=1) - sizes > 0) & (unseen.sum(axis=1) - sizes <= 20)),
             "wrong landlord size for a live farmer decision")
    lo = np.maximum(0, sizes[:, None] - (totals[:, None] - residual))
    hi = np.minimum(sizes[:, None], residual)
    public = (CLASSES >= lo[..., None]) & (CLASSES <= hi[..., None])
    unseen_support = CLASSES <= unseen[..., None]
    p = np.zeros(public.shape, dtype=np.float64)
    for i, total in enumerate(totals):
        m, t = int(total), int(sizes[i])
        den = comb(m, t)
        for r, k_count in enumerate(residual[i]):
            k_count = int(k_count)
            for k in range(int(lo[i, r]), int(hi[i, r]) + 1):
                p[i, r, k] = comb(k_count, k) * comb(m - k_count, t - k) / den
    _require(np.allclose(p.sum(axis=-1), 1.0, rtol=0.0, atol=1e-12),
             "baseline probabilities do not sum to one")
    return p, public, unseen_support


def _reliability(p, outcomes, public, bins):
    # One-vs-rest calibration on physically feasible classes in nontrivial
    # rank rows. Omitting structurally forced outcomes from this diagnostic
    # prevents a pile of trivial 0/1 events from burying miscalibration.
    # Proper scores below still use all classes and all rows.
    selected = public & (public.sum(axis=-1, keepdims=True) > 1)
    k_prob, k_event = p[selected], outcomes[selected]
    if not k_prob.size:
        return {"class_examples": 0, "ece": None, "bins": []}
    bin_ids = np.clip(np.floor(k_prob * bins).astype(int), 0, bins - 1)
    rows = []
    ece = 0.0
    for i in range(bins):
        mask = bin_ids == i
        count = int(mask.sum())
        prob = float(k_prob[mask].mean()) if count else None
        frequency = float(k_event[mask].mean()) if count else None
        if count:
            ece += count * abs(prob - frequency)
        rows.append({"lo": i / bins, "hi": (i + 1) / bins,
                     "n": count, "mean_probability": prob, "observed_frequency": frequency})
    return {"class_examples": int(k_prob.size), "ece": ece / k_prob.size, "bins": rows}


def _score(p, outcomes, public, unseen, sizes, bins):
    true_p = p[outcomes]
    zero_count = int(np.count_nonzero(true_p == 0))
    return {
        # Multiclass, unscaled sum of squared residuals over counts 0..4,
        # averaged over all decision-by-rank examples (range [0,2]).
        "brier_multiclass": float(np.square(p - outcomes).sum(axis=-1).mean()),
        "log_loss_nats": None if zero_count else float(-np.log(true_p).mean()),
        "true_class_zero_probability_count": zero_count,
        "unseen_impossible_mass_per_rank": float(np.sum(p, where=~unseen, axis=-1).mean()),
        "public_impossible_mass_per_rank": float(np.sum(p, where=~public, axis=-1).mean()),
        "expected_teammate_size_abs_error": float(
            np.abs(np.sum(p * CLASSES, axis=(1, 2)) - sizes).mean()),
        "reliability": _reliability(p, outcomes, public, bins),
    }


def evaluate_belief(probabilities, truth_counts, farmer_seats, unseen_counts,
                    teammate_sizes, public_bottom_counts, *, split, bins=10):
    """Compare raw learned marginals with a public-allocation baseline.

    Inputs are aligned by decision; `probabilities` is [N,15,5], label
    `truth_counts` is [N,15] in RANKS order, and `farmer_seats` identifies
    the observer (not the hidden target). All other inputs are observer-legal,
    and may be built with `public_context`. Returns JSON-compatible stats
    per seat and pooled; counts and probabilities are not resampled/reweighted.
    `log_loss_nats=null` with positive zero-probability count means +infinity.
    """
    _require(split == DEV_SPLIT, "only explicitly generated development inputs may be used")
    _require(type(bins) is int and 2 <= bins <= 100, "bins must be an integer in [2,100]")
    baseline, public, unseen = public_rank_baseline(unseen_counts, teammate_sizes, public_bottom_counts)
    n = len(baseline)
    a = np.asarray(probabilities)
    _require(a.shape == (n, len(RANKS), len(CLASSES)) and a.dtype.kind in "fiu",
             "probabilities: expected aligned numeric [N,15,5]")
    p = a.astype(np.float64, copy=False)
    _require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
             and np.allclose(p.sum(axis=-1), 1.0, atol=1e-6, rtol=0),
             "probabilities must lie on the simplex (roundoff tolerance 1e-6)")
    truth = _counts(truth_counts, (n, len(RANKS)), "truth_counts")
    sizes = _counts(teammate_sizes, (n,), "teammate_sizes")
    seats = np.asarray(farmer_seats)
    _require(seats.shape == (n,) and all(s in SEATS for s in seats), "unrecognized farmer seat")
    outcomes = truth[..., None] == CLASSES
    _require(np.all(truth.sum(axis=1) == sizes) and np.all((outcomes & public).any(axis=-1)),
             "hidden truth disagrees with public hand size or remaining bottom reserve; inspect data")

    result = {}
    for seat in (*SEATS, "pooled"):
        take = np.ones(n, dtype=np.bool_) if seat == "pooled" else seats == seat
        s = int(take.sum())
        if s == 0:
            result[seat] = {"decisions": 0, "learned": None, "public_baseline": None}
            continue
        y, f, u, t = outcomes[take], public[take], unseen[take], sizes[take]
        learned = _score(p[take], y, f, u, t, bins)
        public_base = _score(baseline[take], y, f, u, t, bins)
        result[seat] = {
            "decisions": s, "rank_examples": s * len(RANKS),
            "public_forced_rank_examples": int((f.sum(axis=-1) == 1).sum()),
            "mean_public_feasible_classes": float(f.sum(axis=-1).mean()),
            "learned": learned, "public_baseline": public_base,
            "brier_delta_learned_minus_baseline": (
                learned["brier_multiclass"] - public_base["brier_multiclass"]),
            "log_loss_delta_learned_minus_baseline": (
                None if learned["log_loss_nats"] is None else
                learned["log_loss_nats"] - public_base["log_loss_nats"]),
        }
    return {
        "schema": SCHEMA, "split": split, "ranks": RANKS, "count_classes": [0, 1, 2, 3, 4],
        "baseline": "uniform teammate allocation from unseen card copies minus remaining public bottom reserve",
        "baseline_information": "unseen rank counts, public teammate hand size and remaining public bottom",
        "reliability_scope": "feasible count classes only for nontrivial rank marginals; last bin includes 1",
        "limits": ["Individual rank marginals, not a joint posterior or game-strategy inference.",
                   "No learned probability clipping, reconditioning or label leakage in the baseline.",
                   "Per-decision rank-weighted descriptive results; episodes and decisions are not independent."],
        "groups": result,
    }
