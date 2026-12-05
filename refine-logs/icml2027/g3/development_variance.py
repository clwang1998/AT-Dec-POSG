"""G3 development-only method-of-moments diagnostics for crossed win matrices.

Rows are training clusters; columns are a common ordered set of new generated
development deals. The comparison is arm A minus arm B. The caller, not this
module, is responsible for data separation, distinct training-cluster identity,
and (where applicable) the registered matched-training design. This module
never opens files, samples deals, fits policies, or confers release authority.
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np


SCHEMA = "g3-development-crossed-variance-v1"
DEV_SPLIT = "generated-dev-only"
MIN_TRAINING_CLUSTERS = 8
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _is_sha256(value):
    return isinstance(value, (str, np.str_)) and _DIGEST.fullmatch(value) is not None


def _win_matrix(values, name):
    raw = np.asarray(values)
    if raw.ndim != 2 or min(raw.shape) < 2:
        raise ValueError(f"{name} must be a complete matrix with at least two rows and two deals")
    # Reject strings, object arrays and complex arrays; bool is a win flag.
    if raw.dtype.kind not in "biuf" or not np.all((raw == 0) | (raw == 1)):
        raise ValueError(f"{name} must contain only numeric 0/1 win indicators")
    return raw.astype(np.float64)


def _ordered_deals(records, shape, name):
    values = np.asarray(records, dtype=object)
    if values.shape != shape:
        raise ValueError(f"{name} must have one canonical SHA-256 per outcome cell")
    ordered = tuple(values[0].tolist())
    if not all(_is_sha256(value) for value in ordered) or len(set(ordered)) != shape[1]:
        raise ValueError(f"{name} must use unique lowercase canonical SHA-256 deal identities")
    if not bool(np.all(values == np.asarray(ordered, dtype=object))):
        raise ValueError(f"{name} contains missing, reordered, or different row-level deals")
    return ordered


def _anova(matrix_pp):
    """Balanced Y_ij = mu + seed_i + deal_j + interaction_ij (no cell repeats)."""
    n, m = matrix_pp.shape
    mu = float(matrix_pp.mean())
    row_means = matrix_pp.mean(axis=1)
    col_means = matrix_pp.mean(axis=0)
    res = matrix_pp - row_means[:, None] - col_means[None, :] + mu
    df_seed, df_deal, df_interaction = n - 1, m - 1, (n - 1) * (m - 1)
    ms_seed = m * float(np.square(row_means - mu).sum()) / df_seed
    ms_deal = n * float(np.square(col_means - mu).sum()) / df_deal
    ms_interaction = float(np.square(res).sum()) / df_interaction
    return {
        "grand_mean_pp": mu,
        "seed_means_pp": row_means,
        "deal_means_pp": col_means,
        "seed_raw_pp2": (ms_seed - ms_interaction) / m,
        "deal_raw_pp2": (ms_deal - ms_interaction) / n,
        "interaction_raw_pp2": ms_interaction,
        "mean_squares_pp2": {"seed": ms_seed, "deal": ms_deal, "interaction": ms_interaction},
        "degrees_of_freedom": {"seed": df_seed, "deal": df_deal, "interaction": df_interaction},
    }


def _component(value):
    raw = float(value)
    projected = max(0.0, raw)
    return {
        "raw_variance_pp2": raw,
        "projected_variance_pp2": projected,
        "projected_sd_pp": math.sqrt(projected),
        "raw_estimate_negative": raw < 0,
    }


def _arm_summary(anova):
    return {
        "grand_mean_pp": anova["grand_mean_pp"],
        "seed_means_pp": anova["seed_means_pp"].tolist(),
        "training_seed": _component(anova["seed_raw_pp2"]),
        "deal": _component(anova["deal_raw_pp2"]),
        "seed_by_deal_interaction": _component(anova["interaction_raw_pp2"]),
        "mean_squares_pp2": anova["mean_squares_pp2"],
        "degrees_of_freedom": anova["degrees_of_freedom"],
    }


def estimate_development_variance(
    wins_a,
    wins_b,
    *,
    deal_hashes_a,
    deal_hashes_b,
    split,
    design,
    paired_training_manifest_sha256=None,
):
    """Return JSON-serializable development variance component estimates.

    ``wins_*`` must be complete numeric 0/1 matrices and ``deal_hashes_*`` must
    provide one canonical lowercase SHA-256 deal identity per cell. Every row
    must use the same unique deal hashes in identical order, across both arms.
    Split is explicitly ``generated-dev-only``. This assertion cannot verify
    data provenance; do not pass sealed/archived inputs or their digests.

    For ``paired``, row k in both arms must correspond to the same registered
    training pair. The caller supplies the digest of a verified predeclared
    matched-training manifest with this order. The digest format check is not
    authentication of either the contents or the shared training design.
    With ``independent`` the row counts may differ; no manifest is accepted.

    ANOVA uses seed, deal and interaction mean squares. Seed and deal estimates
    are (MS_seed − MS_residual)/m and (MS_deal − MS_residual)/n, respectively;
    MS_residual estimates seed×deal interaction and any unreplicated cell noise.
    Paired components apply ANOVA to cell-by-cell differences. Independent
    components estimate each arm's seed and interaction variances separately.
    The common deal contrast is Var_j(mean_Aj − mean_Bj) minus each arm's
    interaction variance divided by that arm's training count. This correction
    assumes independent training clusters across arms and separates common
    deal sampling variation from interaction, without treating the two arms'
    outcomes on the same deal as independent. Every raw estimate is retained;
    max(0, estimate) is a planning projection, not evidence of a zero effect.
    No intervals, tests, coverage claims, or final go/no-go are produced.
    """
    if split != DEV_SPLIT:
        raise ValueError("only explicitly generated-dev-only inputs may be used")
    if design not in ("paired", "independent"):
        raise ValueError("design must be paired or independent")
    if design == "paired":
        if not _is_sha256(paired_training_manifest_sha256):
            raise ValueError("paired rows require a predeclared training manifest SHA-256")
    elif paired_training_manifest_sha256 is not None:
        raise ValueError("independent rows cannot specify a paired training manifest")

    a, b = _win_matrix(wins_a, "wins_a"), _win_matrix(wins_b, "wins_b")
    na, ma = a.shape
    nb, mb = b.shape
    if ma != mb or (design == "paired" and na != nb):
        raise ValueError("both arms need the same deals and paired arms need the same number of rows")
    deals_a = _ordered_deals(deal_hashes_a, a.shape, "deal_hashes_a")
    deals_b = _ordered_deals(deal_hashes_b, b.shape, "deal_hashes_b")
    if deals_a != deals_b:
        raise ValueError("deal identities or their order differ between arms")

    a *= 100.0
    b *= 100.0
    arm_a, arm_b = _anova(a), _anova(b)
    smallest_cluster_count = min(na, nb)
    estimate = {
        "schema": SCHEMA,
        "status": "DEVELOPMENT_ONLY_NO_CONFIRMATORY_RELEASE",
        "split": split,
        "design": design,
        "comparison": "arm_a_minus_arm_b",
        "unit": "percentage_points",
        "n_seed_clusters_arm_a": na,
        "n_seed_clusters_arm_b": nb,
        "n_common_deals": ma,
        "ordered_deal_hashes_sha256": hashlib.sha256("\n".join(deals_a).encode("ascii")).hexdigest(),
        "paired_training_manifest_sha256": paired_training_manifest_sha256,
        "grand_contrast_pp": arm_a["grand_mean_pp"] - arm_b["grand_mean_pp"],
        "n_below_prespecified_exploratory_cutoff": smallest_cluster_count < MIN_TRAINING_CLUSTERS,
        "arm_a": _arm_summary(arm_a),
        "arm_b": _arm_summary(arm_b),
        "warnings": [
            "Point estimates only; no final seed-size or release decision, no interval or power estimate.",
            "Caller must attest generated development provenance and distinct independent training clusters, or ordered verified pairs.",
            "Additive crossed components are second-moment summaries; the interaction absorbs cell noise without within-cell replicates.",
            "Negative raw estimates are retained; a zero projection is not evidence of absent variation.",
        ],
    }
    if smallest_cluster_count < MIN_TRAINING_CLUSTERS:
        estimate["warnings"].append("Fewer than eight training pairs or clusters per arm: exploratory-only under G3.")

    if design == "paired":
        paired = _anova(a - b)
        estimate["paired_contrast"] = _arm_summary(paired)
    else:
        deal_diff = arm_a["deal_means_pp"] - arm_b["deal_means_pp"]
        uncorrected = float(np.var(deal_diff, ddof=1))
        adjustment_a, adjustment_b = arm_a["interaction_raw_pp2"] / na, arm_b["interaction_raw_pp2"] / nb
        estimate["independent_contrast"] = {
            "shared_deal_contrast": _component(uncorrected - adjustment_a - adjustment_b),
            "observed_deal_mean_contrast_variance_pp2": uncorrected,
            "interaction_correction_arm_a_pp2": adjustment_a,
            "interaction_correction_arm_b_pp2": adjustment_b,
        }
    return estimate
