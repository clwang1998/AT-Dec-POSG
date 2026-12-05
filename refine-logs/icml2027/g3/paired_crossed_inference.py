"""Pure G3 development inference: crossed training-seed/initial-deal bootstrap.

The caller supplies complete binary seed-by-deal matrices with explicit keys.
This module does no I/O and provides no release, efficacy, or precision gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math

import numpy as np


SCHEMA = "g3-generated-dev-crossed-bootstrap-v1"
DEV_SPLIT = "generated-dev-only"
MIN_CLUSTERS = 8
MIN_RESAMPLES = 20_000
MAX_RESAMPLES = 100_000
MAX_DEALS = 50_000
MAX_SEEDS_PER_ARM = 128
MAX_CELL_RESAMPLE_WORK = 50_000_000_000
RNG_BLOCK_SIZE = 32
# Two preregistered, two-sided intervals: Bonferroni family target 95%.
CI_LEVEL = 0.975
TAIL = (1.0 - CI_LEVEL) / 2.0


@dataclass(frozen=True)
class Arm:
    seed_ids: tuple
    deal_ids: tuple
    outcomes: np.ndarray


@dataclass(frozen=True)
class Contrast:
    name: str
    left: str
    right: str
    paired: bool = False


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _keys(ids, maximum, label):
    _require(isinstance(ids, (tuple, list)) and 1 <= len(ids) <= maximum, f"{label}: invalid key count")
    cleaned = []
    for k in ids:
        if isinstance(k, np.integer):
            k = int(k)
        _require(type(k) is int or (type(k) is str and bool(k)), f"{label}: keys must be integers or nonempty strings")
        cleaned.append(k)
    _require(len(set(cleaned)) == len(cleaned), f"{label}: duplicate keys")
    return tuple(cleaned)


def _order(keys):
    return sorted(range(len(keys)), key=lambda i: (type(keys[i]) is str, keys[i]))


def _prepare(arms, contrasts):
    _require(isinstance(arms, dict) and 2 <= len(arms) <= 4 and
             all(type(name) is str and name for name in arms), "supply 2..4 named arms")
    _require(isinstance(contrasts, (tuple, list)) and len(contrasts) == 2 and
             all(type(c) is Contrast for c in contrasts), "the preregistered family must contain two contrasts")
    _require(all(type(c.name) is str and c.name and type(c.left) is str and type(c.right) is str
                 and c.left in arms and c.right in arms and c.left != c.right and type(c.paired) is bool
                 for c in contrasts), "invalid contrast name, arm or pairing mode")
    _require(len({c.name for c in contrasts}) == 2 and len({frozenset((c.left, c.right)) for c in contrasts}) == 2,
             "contrasts must have distinct names and arm pairs")
    _require(set(arms) == {a for c in contrasts for a in (c.left, c.right)}, "unused arm in inference input")
    matrices, seed_keys, deal_keys = {}, {}, None
    for name, arm in arms.items():
        _require(type(arm) is Arm, f"{name}: expected an Arm")
        seeds = _keys(arm.seed_ids, MAX_SEEDS_PER_ARM, f"{name} training seeds")
        deals = _keys(arm.deal_ids, MAX_DEALS, f"{name} shared deals")
        arr = np.asarray(arm.outcomes)
        _require(arr.shape == (len(seeds), len(deals)) and arr.dtype.kind in "biuf" and
                 bool(((arr == 0) | (arr == 1)).all()), f"{name}: expected a complete binary [seed, deal] matrix")
        si, di = _order(seeds), _order(deals)
        seed_keys[name] = tuple(seeds[i] for i in si)
        current_deals = tuple(deals[i] for i in di)
        _require(deal_keys is None or current_deals == deal_keys, "all arms must cover the same initial-deal keys")
        deal_keys = current_deals
        matrices[name] = np.ascontiguousarray(arr[np.ix_(si, di)], dtype=np.float64)

    groups = {name: {name} for name in arms}
    # Reuse a shared arm's seed draws across contrasts. A paired link shares
    # the aligned training-row stream throughout its connected component.
    for c in contrasts:
        if c.paired:
            _require(seed_keys[c.left] == seed_keys[c.right], f"{c.name}: paired training keys do not align")
            merged = groups[c.left] | groups[c.right]
            for name in merged:
                groups[name] = merged
    for c in contrasts:
        _require(c.paired or c.right not in groups[c.left], f"{c.name}: independent contrast conflicts with pairing links")
    return matrices, seed_keys, deal_keys, {name: tuple(sorted(group)) for name, group in groups.items()}


def _identity(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _rng(seed, block, namespace):
    # Stream identifiers are stable across process hash salting, dictionary
    # order and compute-batch choices. No shared mutable NumPy global RNG.
    material = sha256(_identity((SCHEMA, seed, block, namespace))).digest()
    entropy = [int.from_bytes(material[i:i+4], "little") for i in range(0, len(material), 4)]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def _counts(rng, size, rows):
    selected = rng.integers(0, size, size=(rows, size), dtype=np.int32)
    counts = np.empty((rows, size), dtype=np.float64)
    for i, sample in enumerate(selected):
        counts[i] = np.bincount(sample, minlength=size)
    return counts


def _seed_sensitivity(left, right, paired, point_pp):
    # Same fixed evaluation deals; only variation across training seeds.
    # Work in integer win totals until the end, so exact constant paired
    # differences do not acquire tiny artificial variability from division.
    d = left.shape[1]
    left_wins, right_wins = left.sum(axis=1), right.sum(axis=1)
    if paired:
        difference = left_wins-right_wins
        dof = float(len(difference)-1)
        se = math.sqrt(float(difference.var(ddof=1))/len(difference)) / d
        method = "paired-student-t"
    else:
        n, m = len(left_wins), len(right_wins)
        v1, v2 = float(left_wins.var(ddof=1))/n, float(right_wins.var(ddof=1))/m
        divisor = v1*v1/(n-1) + v2*v2/(m-1)
        dof = (v1+v2)**2/divisor if divisor else None
        se = math.sqrt(v1+v2) / d
        method = "welch-t"
    if se == 0.0:
        # The degenerate observed training axis is not evidence about the
        # uncertainty of future training seeds. Keep this explicit.
        return {"method": method, "level": CI_LEVEL, "dof": dof, "se_pp": 0.,
                "interval_pp": None, "status": "zero_observed_training_variance"}
    from scipy.stats import t as student_t
    halfwidth = float(student_t.ppf(1.0-TAIL, dof)) * 100.0 * se
    return {"method": method, "level": CI_LEVEL, "dof": dof, "se_pp": 100.0*se,
            "interval_pp": [point_pp-halfwidth, point_pp+halfwidth], "status": "sensitivity_only"}


def crossed_inference(arms, contrasts, *, seed, split=DEV_SPLIT, n_resamples=MIN_RESAMPLES, batch_size=32):
    """Compute left-minus-right WP differences (pp), never a release decision.

    `Arm` keys may be in arbitrary input order. Paired contrasts require the
    exact same *pre-registered pair IDs*; independent arms may reuse integers
    as local labels, but do not share row draws. The caller must establish the
    pairing provenance and ensure all inputs are generated development data.

    Bootstrap with replacement on both axes: each replicate draws one common
    initial-deal column vector for the entire family, then a row vector for
    each paired component or singleton arm. Each arm's mean includes the full
    Cartesian product of the selected rows and columns, with multiplicity.
    At least 8 training clusters per arm/pair and two deal clusters are needed
    for a method interval; smaller inputs return descriptive points only.
    Requires SciPy for nondegenerate seed-only t/Welch sensitivity.
    """
    _require(split == DEV_SPLIT, "only generated development results are in scope")
    _require(type(seed) is int and 0 <= seed < 2**64, "seed must be an unsigned 64-bit Python integer")
    _require(type(n_resamples) is int and 1 <= n_resamples <= MAX_RESAMPLES,
             f"n_resamples must be in [1,{MAX_RESAMPLES}]")
    _require(type(batch_size) is int and 1 <= batch_size <= RNG_BLOCK_SIZE,
             f"batch_size must be in [1,{RNG_BLOCK_SIZE}]")
    matrices, seeds, deals, groups = _prepare(arms, contrasts)
    d = len(deals)
    records, eligible = {}, []
    for c in contrasts:
        left, right = matrices[c.left], matrices[c.right]
        n, m = len(left), len(right)
        reasons = []
        if min(n, m) < MIN_CLUSTERS:
            reasons.append("fewer_than_8_training_clusters")
        if d < 2:
            reasons.append("fewer_than_2_deal_clusters")
        point_pp = float((left.mean()-right.mean()) * 100.0)
        records[c.name] = {"left": c.left, "right": c.right, "paired": c.paired, "deals": d,
                           "left_training_seeds": n, "right_training_seeds": m,
                           "training_pairs": n if c.paired else None, "difference_pp": point_pp,
                           "left_wp_percent": float(100.*left.mean()), "right_wp_percent": float(100.*right.mean()),
                           "status": "descriptive_only" if reasons else "development_method_interval_only",
                           "reasons": reasons, "bootstrap_interval_pp": None, "bootstrap_halfwidth_pp": None,
                           "seed_only_sensitivity": None}
        if not reasons:
            eligible.append(c)

    if eligible:
        _require(n_resamples >= MIN_RESAMPLES, f"eligible bootstrap needs at least {MIN_RESAMPLES} replicates")
        active_names = sorted({name for c in eligible for name in (c.left, c.right)})
        _require(n_resamples*d*sum(len(matrices[n]) for n in active_names) <= MAX_CELL_RESAMPLE_WORK,
                 "requested bootstrap exceeds the bounded development-work budget")
        draws = {c.name: np.empty(n_resamples, dtype=np.float64) for c in eligible}
        active_groups = sorted({groups[name] for name in active_names})
        for start in range(0, n_resamples, RNG_BLOCK_SIZE):
            block = start // RNG_BLOCK_SIZE
            count = min(RNG_BLOCK_SIZE, n_resamples-start)
            deal_multiplicity = _counts(_rng(seed, block, ("deals",)), d, count)
            seed_multiplicity = {g: _counts(_rng(seed, block, ("training", g)), len(matrices[g[0]]), count)
                                 for g in active_groups}
            for lo in range(0, count, batch_size):
                hi = min(count, lo+batch_size)
                weighted_deals = deal_multiplicity[lo:hi]
                values = {}
                for name in active_names:
                    # All dot products operate on exact integer counts, within
                    # exact float64 integer range. Divide only after summation,
                    # keeping these draws invariant to compute chunking.
                    seed_totals = weighted_deals @ matrices[name].T
                    weighted_seeds = seed_multiplicity[groups[name]][lo:hi]
                    values[name] = (seed_totals*weighted_seeds).sum(axis=1) / (d*len(matrices[name]))
                for c in eligible:
                    draws[c.name][start+lo:start+hi] = 100.0*(values[c.left]-values[c.right])

        for c in eligible:
            record = records[c.name]
            lo, hi = map(float, np.quantile(draws[c.name], (TAIL, 1.0-TAIL), method="linear"))
            record["bootstrap_interval_pp"] = [lo, hi]
            record["bootstrap_halfwidth_pp"] = (hi-lo)/2.0
            record["bootstrap_degenerate"] = lo == hi
            record["seed_only_sensitivity"] = _seed_sensitivity(matrices[c.left], matrices[c.right], c.paired,
                                                                record["difference_pp"])

    return {"schema": SCHEMA, "split": split, "scope": "generated_development_only", "gate_pass": False,
            "authorizes_formal_training_or_release": False, "two_sided_family_coverage_target": 0.95,
            "method": "crossed-percentile-bootstrap", "per_contrast_ci_level": CI_LEVEL,
            "n_resamples_requested": n_resamples, "n_resamples_used": n_resamples if eligible else 0,
            "rng": {"algorithm": "PCG64", "seed": seed, "fixed_block_size": RNG_BLOCK_SIZE,
                    "deal_keys_sha256": sha256(_identity(deals)).hexdigest(),
                    "training_stream_components": {n: list(g) for n, g in sorted(groups.items())}},
            "per_arm_per_seed": {name: [{"seed_id": key, "wp_percent": 100.*int(wins)/d}
                                       for key, wins in zip(seeds[name], matrices[name].sum(axis=1))]
                                 for name in sorted(matrices)},
            "contrasts": records,
            "limits": ["Exactly two preregistered WP comparisons; no formal gate or coverage guarantee.",
                       "Equal-size matrices or equal seed integers alone do not establish pairing provenance.",
                       "Seed-only sensitivity treats the common deal set as fixed."]}
