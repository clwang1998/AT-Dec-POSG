"""Cloud-only G3 analytical sensitivity, never a data analysis or launch gate."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys


CORE_N = (5, 8, 12, 16)
CORE_TRAINING_SD_PP = (0.5, 1.0, 2.09, 3.0)
DEFAULT_M = (3000, 10000)
TESTS = ((1.0, 0.0), (2.0, 1.0))  # (true difference, null margin), pp
FAMILY_CONFIDENCE = 0.95
FAMILY_SIZE = 2
MARGINAL_CONFIDENCE = 0.975
CRITICAL_QUANTILE = 1 - (1 - MARGINAL_CONFIDENCE) / 2
DEFAULT_DEAL_SCENARIOS = {
    # Shared deal contrast, paired interaction, independent interactions A/B.
    # All are assumptions in pp, not pilot estimates.
    "lighter_hypothetical": (5.0, 20.0, 14.0, 14.0),
    "reference_hypothetical": (12.5, 40.0, 28.3, 28.3),
    "larger_hypothetical": (25.0, 60.0, 42.0, 42.0),
}


def bounded_int(text, low, high):
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(f"integer must be between {low} and {high}")
    return value


def sd_pp(text, max_pp=100.0):
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a standard deviation in pp") from exc
    if not math.isfinite(value) or not 0.001 <= value <= max_pp:
        raise argparse.ArgumentTypeError(f"standard deviation must be in [0.001, {max_pp}] pp")
    return value


def parse_independent_seed_pair(spec):
    args = spec.split(":")
    if len(args) != 2:
        raise argparse.ArgumentTypeError("expected A_seed_sd_pp:B_seed_sd_pp")
    return tuple(sd_pp(x, max_pp=50.0) for x in args)


def parse_deal_scenario(spec):
    args = spec.split(":")
    if len(args) != 5 or not args[0] or len(args[0]) > 48 or not all(
        c.isascii() and (c.isalnum() or c in "_-") for c in args[0]
    ):
        raise argparse.ArgumentTypeError(
            "expected NAME:SHARED_DEAL_SD:PAIRED_INTERACTION_SD:ARM_A_INTERACTION_SD:ARM_B_INTERACTION_SD"
        )
    return args[0], (sd_pp(args[1]), sd_pp(args[2]), sd_pp(args[3], 50.0), sd_pp(args[4], 50.0))


def rounded(x):
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("nonfinite SciPy result; unsupported sensitivity corner")
    return round(value, 10)


def precision_row(variance_with_df, t, chi2, nct):
    # Independent normal random effects are approximated as independent
    # chi-square variance estimators with the listed component dfs.
    total_variance = sum(v for v, _ in variance_with_df)
    se = math.sqrt(total_variance)
    df = total_variance**2 / sum(v*v/d for v, d in variance_with_df)
    critical = t.ppf(CRITICAL_QUANTILE, df)
    # This approximates the median random CI width under the scaled chi-square
    # Welch surrogate, not the median of the future crossed-bootstrap interval.
    median_halfwidth = critical * se * math.sqrt(chi2.ppf(0.5, df) / df)
    powers = [nct.sf(critical, df, (truth - null) / se) for truth, null in TESTS]
    if not all(0 <= x <= 1 for x in powers):
        raise ValueError("noncentral t returned power outside [0, 1]")
    return [rounded(se), rounded(df), rounded(critical * se), rounded(median_halfwidth),
            rounded(powers[0]), rounded(powers[1]),
            bool(median_halfwidth <= 1.0), bool(powers[0] >= 0.8)]


def run(args):
    if platform.system() != "Linux":
        raise SystemExit("G3 sensitivity must run on the approved Linux cloud CPU, not locally.")
    try:
        import scipy
        from scipy.stats import chi2, nct, t
    except ImportError as exc:
        raise SystemExit("SciPy is required in the approved cloud CPU environment.") from exc

    seed_counts = sorted(set(CORE_N) | set(args.extra_seed_count))
    deal_counts = sorted(set(args.deal_count or DEFAULT_M))
    paired_sds = sorted(set(CORE_TRAINING_SD_PP) | set(args.extra_paired_seed_sd))
    symmetric = [("hypothetical_symmetric", sd, sd) for sd in CORE_TRAINING_SD_PP]
    independent_sds = sorted(set(symmetric + [
        ("hypothetical_supplemental", a, b) for a, b in args.extra_independent_seed_sd
    ]))
    deal_scenarios = dict(DEFAULT_DEAL_SCENARIOS)
    for name, settings in args.extra_deal_scenario:
        if name in deal_scenarios:
            raise SystemExit("duplicate or reserved deal scenario: " + name)
        deal_scenarios[name] = settings

    rows = []
    for n in seed_counts:
        for m in deal_counts:
            for deal_id, (deal_sd, paired_ix, a_ix, b_ix) in deal_scenarios.items():
                df_ix = (n-1)*(m-1)
                var_deal = deal_sd**2/m
                for sd in paired_sds:
                    var_train, var_ix = sd**2/n, paired_ix**2/(n*m)
                    source = "legacy_paired_reference_only" if sd == 2.09 else "hypothetical_paired"
                    rows.append(["paired", source, sd, None, None, n, m, deal_id,
                                 rounded(var_train), rounded(var_deal), rounded(var_ix),
                                 *precision_row(((var_train, n-1), (var_deal, m-1), (var_ix, df_ix)), t, chi2, nct)])
                for source, a_sd, b_sd in independent_sds:
                    va, vb = a_sd**2/n, b_sd**2/n
                    ia, ib = a_ix**2/(n*m), b_ix**2/(n*m)
                    rows.append(["independent", source, None, a_sd, b_sd, n, m, deal_id,
                                 rounded(va+vb), rounded(var_deal), rounded(ia+ib),
                                 *precision_row(((va, n-1), (vb, n-1), (var_deal, m-1),
                                                 (ia, df_ix), (ib, df_ix)), t, chi2, nct)])

    return {
        "status": "SCENARIO_ONLY_NO_CONFIRMATORY_RELEASE",
        "provider": args.cloud_provider,
        "device": "cpu",
        "python": platform.python_version(), "scipy": scipy.__version__,
        "unit": "percentage_points",
        "observed_or_generated_deal_records": "none",
        "random_draws": 0,
        "primary_comparisons_for_planning": {
            "A+B_minus_A": "paired scenarios only apply if common training-randomness provenance is validated",
            "A+B_minus_belief": "independent training arms by default; same evaluation deals",
        },
        "settings": {
            "family_target_confidence": FAMILY_CONFIDENCE,
            "test_family_size": FAMILY_SIZE, "marginal_two_sided_confidence": MARGINAL_CONFIDENCE,
            "positive_lower_endpoint_critical_quantile": rounded(CRITICAL_QUANTILE),
            "planned_seed_counts_per_arm": list(CORE_N),
            "supplemental_seed_counts_per_arm": [n for n in seed_counts if n not in CORE_N],
            "hypothetical_common_deal_counts": deal_counts,
            "deal_scenario_value_columns": [
                "shared_deal_contrast_sd_pp", "paired_seed_x_deal_contrast_sd_pp",
                "independent_arm_a_seed_x_deal_sd_pp", "independent_arm_b_seed_x_deal_sd_pp",
            ],
            "deal_scenarios_all_hypothetical": deal_scenarios,
        },
        "method": {
            "paired_variance": "paired training contrast variance/n + shared deal contrast variance/m + paired interaction contrast variance/(n*m)",
            "independent_variance": "(sum of both arms' training variances)/n + shared deal contrast variance/m + (sum of both arms' interaction variances)/(n*m)",
            "degrees_of_freedom": "Welch-Satterthwaite from independent variance-component surrogates; seed df=n-1 per component, deal df=m-1, interaction df=(n-1)*(m-1), equal n per arm",
            "halfwidth": "Student t critical times assumed SE; approximate median also multiplies by sqrt(chi-square median/df)",
            "power": "per-contrast probability a Bonferroni marginal two-sided interval's lower endpoint exceeds the indicated null; noncentral Student t survival tail",
            "legacy_reference": "2.09 pp was previously reported for three old paired H/L seed contrasts. Applying that number to new arms, including treating it as a per-arm independent SD, is hypothetical; no old file is read.",
        },
        "warnings": [
            "No game data, empirical variance, acceptance result, evaluated sample size, or seed-count recommendation.",
            "Additive crossed policy-seed and deal effects and normal variance-component surrogates are assumptions. Bootstrap coverage, actual experimental precision, and the design's validity require independent development evidence.",
            "This is not joint power across the two comparisons, which share an algorithm/possibly correlated estimates. Neither test is an equivalence-power calculation.",
            "The two positive-endpoint power columns coincide under this fixed-variance model because both true-to-null gaps are exactly 1 pp.",
            "Fewer than eight training clusters remains exploratory under the G3 draft, even if a scenario row satisfies a numerical flag.",
        ],
        "historic_rule_of_thumb_not_used_as_a_gate": {
            "n": 5, "paired_training_sd_pp": 2.09, "unadjusted_95_percent_t_halfwidth_pp": rounded(
                t.ppf(0.975, 4)*2.09/math.sqrt(5)
            ),
            "scope": "ignores deal and interaction variance only to explain the archived rule of thumb; not included in the scenario grid",
        },
        "columns": [
            "design", "training_sd_provenance", "paired_seed_contrast_sd_pp",
            "independent_seed_arm_a_sd_pp", "independent_seed_arm_b_sd_pp",
            "n_seeds_per_arm", "m_common_deals_hypothetical", "deal_scenario",
            "training_contribution_variance_pp2", "common_deal_contribution_variance_pp2",
            "interaction_contribution_variance_pp2", "assumed_se_pp", "approx_t_df",
            "bonferroni_marginal_97p5_reference_halfwidth_pp",
            "bonferroni_marginal_97p5_approx_median_halfwidth_pp", "power_true_1_pp_vs_0_pp",
            "power_true_2_pp_vs_1_pp", "scenario_only_median_halfwidth_le_1_pp",
            "scenario_only_power_1_pp_vs_0_pp_ge_80pct",
        ],
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("codex", "grok"), required=True)
    parser.add_argument("--extra-seed-count", action="append", type=lambda s: bounded_int(s, 2, 1024), default=[])
    parser.add_argument("--deal-count", action="append", type=lambda s: bounded_int(s, 2, 10000000))
    parser.add_argument("--extra-paired-seed-sd", action="append", type=sd_pp, default=[])
    parser.add_argument("--extra-independent-seed-sd", action="append",
                        type=parse_independent_seed_pair, default=[])
    parser.add_argument("--extra-deal-scenario", action="append", type=parse_deal_scenario, default=[])
    parser.add_argument("--output", type=Path, help="optional NEW JSON artifact path (never overwrites)")
    args = parser.parse_args()
    if any(len(x) > 12 for x in (args.extra_seed_count, args.deal_count or [],
                                  args.extra_paired_seed_sd, args.extra_independent_seed_sd,
                                  args.extra_deal_scenario)):
        parser.error("at most 12 supplemental values per option")
    result = run(args)
    # Compact single-line strict JSON keeps cloud stdout retrieval practical.
    payload = json.dumps(result, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(payload)
    else:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
        print(json.dumps({"status": result["status"], "cases": len(result["cases"]),
                          "receipt": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
