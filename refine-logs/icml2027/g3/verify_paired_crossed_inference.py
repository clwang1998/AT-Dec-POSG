"""Cloud CPU-only arithmetic checks: entirely synthetic binary arrays, no games/data."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCHEMA = "g3-crossed-inference-arithmetic-guard-v1"
SEED = 2_701_910_301
RESAMPLES = 20_000
PAIRS = tuple(range(100, 108))
DEALS = (601, 602)


def need(ok, why):
    if not ok:
        raise AssertionError(why)


def near(actual, expected, why):
    need(math.isclose(actual, expected, abs_tol=1e-11, rel_tol=1e-11), why)


def exact_pair(actual, expected, why):
    need(actual is not None and len(actual) == 2 and len(expected) == 2, why)
    for a, e in zip(actual, expected):
        near(a, e, why)


def reject(call, fragment):
    try:
        call()
    except ValueError as error:
        need(fragment in str(error), f"unexpected refusal: {error}")
        return str(error)
    raise AssertionError(f"expected input to be rejected: {fragment}")


def run(receipt, expected_commit):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    receipt["git_commit"] = commit
    need(re.fullmatch(r"[0-9a-f]{40}", commit) is not None and commit == expected_commit, "wrong checkout SHA")
    sources = (Path(__file__).resolve(), HERE/"paired_crossed_inference.py")
    for source in sources:
        committed = subprocess.check_output(["git", "show", f"{commit}:{source.relative_to(ROOT)}"], cwd=ROOT)
        need(source.read_bytes() == committed, f"checkout source differs from commit: {source.name}")
    receipt["source_sha256"] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources}
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    import numpy as np
    import scipy
    from scipy.stats import t
    from paired_crossed_inference import Arm, Contrast, crossed_inference

    receipt["runtime"] = {"platform": platform.platform(), "python": platform.python_version(),
                          "numpy": np.__version__, "scipy": scipy.__version__}
    contrasts = (Contrast("paired", "alpha", "beta", paired=True), Contrast("independent", "alpha", "gamma"))
    records = receipt["checks"]

    def check(arms, *, n=RESAMPLES, batch=32, family=contrasts):
        return crossed_inference(arms, family, seed=SEED, n_resamples=n, batch_size=batch)

    def arms_with(n, d, values):
        keys, deals = PAIRS[:n], DEALS[:d]
        return {name: Arm(keys, deals, a) for name, a in zip(("alpha", "beta", "gamma"), values)}

    small = arms_with(7, 2, (np.ones((7, 2)), np.zeros((7, 2)), np.ones((7, 2))))
    few = check(small, n=1)
    need(few["n_resamples_used"] == 0 and few["gate_pass"] is False and
         few["authorizes_formal_training_or_release"] is False, "under-eight analysis improperly crossed gate")
    need(all(r["status"] == "descriptive_only" and r["bootstrap_interval_pp"] is None and
             r["seed_only_sensitivity"] is None and r["reasons"] == ["fewer_than_8_training_clusters"]
             for r in few["contrasts"].values()), "under-eight report contains an interval")
    near(few["contrasts"]["paired"]["difference_pp"], 100., "incorrect under-eight point estimate")
    records["under_8_descriptive"] = True

    # Even though A and B are not constant across deals, if we share the
    # two sampled deal columns their wins tie *on every draw*. A/C difference
    # is the share of sampled wins from binomial(2,.5): 0,50,100 pp.
    varying_deals = np.tile([0, 1], (8, 1))
    zero = np.zeros((8, 2), dtype=np.int8)
    deal_only = arms_with(8, 2, (varying_deals, varying_deals.copy(), zero))
    exact = check(deal_only)
    need(exact["n_resamples_used"] == RESAMPLES and exact["per_contrast_ci_level"] == .975 and
         exact["two_sided_family_coverage_target"] == .95, "wrong bootstrap or Bonferroni budget")
    paired, independent = (exact["contrasts"][name] for name in ("paired", "independent"))
    exact_pair(paired["bootstrap_interval_pp"], [0, 0], "common deal columns did not cancel exactly")
    exact_pair(independent["bootstrap_interval_pp"], [0, 100], "wrong binomial deal-axis percentiles")
    near(independent["difference_pp"], 50., "wrong deal-only WP difference")
    for r in (paired, independent):
        need(r["seed_only_sensitivity"]["interval_pp"] is None and
             r["seed_only_sensitivity"]["status"] == "zero_observed_training_variance",
             "constant training totals yielded false seed precision")
    records["exactly_8_deal_axis_and_family"] = {"paired_pp": paired["bootstrap_interval_pp"],
                                               "independent_pp": independent["bootstrap_interval_pp"]}

    # Distinct true matched pairs. Identical numerical labels for gamma
    # do not make it a paired arm. Hand-check both seed-only interval forms.
    a = np.repeat([0, 1, 0, 1, 0, 1, 0, 1], 2).reshape(8, 2)
    b = np.repeat([0, 0, 0, 1, 0, 0, 0, 1], 2).reshape(8, 2)
    c = np.repeat([0, 1, 0, 1, 0, 1, 1, 1], 2).reshape(8, 2)
    seed_only = arms_with(8, 2, (a, b, c))
    analytic = check(seed_only)
    worked = {}
    for name, point, se2, dof in (
        ("paired", 25., 3./112., 7.),
        ("independent", -12.5, 31./448., (31.**2*7.)/(16.**2+15.**2)),
    ):
        report = analytic["contrasts"][name]
        sensitivity = report["seed_only_sensitivity"]
        se = 100.*math.sqrt(se2)
        half = se*float(t.ppf(.9875, dof))
        near(report["difference_pp"], point, "wrong seed-only contrast point")
        near(sensitivity["se_pp"], se, "wrong hand-computed t/Welch standard error")
        near(sensitivity["dof"], dof, "wrong hand-computed t/Welch degrees of freedom")
        exact_pair(sensitivity["interval_pp"], [point-half, point+half], "wrong 97.5% sensitivity tails")
        worked[name] = sensitivity
    # Six zero pair differences and two +1. Bootstrap is Binomial(8,.25)/8,
    # whose 1.25%/98.75% endpoints are 0 and 5 successes respectively.
    # Also compute an independent finite-sum distribution for the disjoint
    # row draws despite identical numerical IDs: Bin(8,.5) - Bin(8,.625).
    exact_pair(analytic["contrasts"]["paired"]["bootstrap_interval_pp"], [0, 62.5],
               "paired bootstrap did not preserve training cluster pairing")
    pmf = {j: 0. for j in range(-8, 9)}
    for x in range(9):
        for y in range(9):
            pmf[x-y] += (math.comb(8, x) * .5**8 * math.comb(8, y) * .625**y * .375**(8-y))

    def finite_ppf(p):
        mass = 0.
        for j, weight in pmf.items():
            mass += weight
            if mass >= p:
                return 100.*j/8.
        raise AssertionError("finite binomial reference lost probability mass")

    actual_independent = analytic["contrasts"]["independent"]["bootstrap_interval_pp"]
    reference = [finite_ppf(.0125), finite_ppf(.9875)]
    need(all(abs(a-r) <= 12.5 for a, r in zip(actual_independent, reference)),
         "independent-rows bootstrap disagrees with the finite convolution")
    need(analytic["rng"]["training_stream_components"] == {"alpha": ["alpha", "beta"],
         "beta": ["alpha", "beta"], "gamma": ["gamma"]}, "pairing RNG component changed")
    records["seed_only_student_and_welch"] = worked
    records["independent_seed_bootstrap"] = {"reference_interval_pp": reference,
                                             "observed_interval_pp": actual_independent,
                                             "simulation_tolerance_pp": 12.5}

    def permuted(arm):
        ix = [4, 2, 7, 3, 0, 5, 1, 6]
        return Arm(tuple(arm.seed_ids[i] for i in ix), tuple(reversed(arm.deal_ids)), arm.outcomes[ix, ::-1])

    reordered = {name: permuted(arm) if name != "beta" else arm for name, arm in reversed(tuple(seed_only.items()))}
    recomputed = check(reordered, batch=7, family=tuple(reversed(contrasts)))
    stable = lambda obj: json.dumps(obj, sort_keys=True, allow_nan=False)
    need(stable(analytic) == stable(recomputed), "input order, contrast order or compute batch changed RNG output")
    records["ordering_and_compute_batch_invariant"] = True

    bad_seed = {**seed_only, "beta": Arm((*PAIRS[:-1], 987), DEALS, b)}
    bad_deal = {**seed_only, "gamma": Arm(PAIRS, (601, 999), c)}
    dup = {**seed_only, "beta": Arm((*PAIRS[:-1], PAIRS[0]), DEALS, b)}
    corrupt = c.astype(float)
    corrupt[0, 0] = np.nan
    bad_matrix = {**seed_only, "gamma": Arm(PAIRS, DEALS, corrupt)}
    records["failure_guards"] = {
        "paired_keys": reject(lambda: check(bad_seed), "paired training keys do not align"),
        "deal_keys": reject(lambda: check(bad_deal), "same initial-deal keys"),
        "duplicate_seed": reject(lambda: check(dup), "duplicate keys"),
        "nonbinary_or_missing_result": reject(lambda: check(bad_matrix), "complete binary"),
        "too_few_eligible_draws": reject(lambda: check(seed_only, n=RESAMPLES-1), "at least 20000"),
        "wrong_family": reject(lambda: check(seed_only, family=contrasts[:1]), "must contain two contrasts"),
        "wrong_split": reject(lambda: crossed_inference(seed_only, contrasts, seed=SEED, split="not-dev"),
                              "only generated development"),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("codex", "grok"), required=True)
    parser.add_argument("--expected-commit", required=True, help="full 40-digit deployment SHA")
    parser.add_argument("--output", type=Path, help="optional exclusive new JSON file directly under /tmp")
    args = parser.parse_args()
    if platform.system() != "Linux" or re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        parser.error("designated Linux cloud CPU and a full lower-case deployment SHA required")
    if args.output is not None and args.output.parent.resolve() != Path("/tmp").resolve():
        parser.error("--output must be directly under /tmp")
    receipt = {"schema": SCHEMA, "provider": args.cloud_provider, "expected_commit": args.expected_commit,
               "input": "hand-constructed synthetic binary arrays", "formal_training_or_release": False,
               "rng_seed": SEED, "eligible_draws_per_invocation": RESAMPLES, "checks": {}}
    try:
        run(receipt, args.expected_commit)
        receipt.update(status="PASS_CROSSED_INFERENCE_ARITHMETIC", script_exit_code=0)
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc(file=sys.stderr)
        receipt.update(status="FAIL_CROSSED_INFERENCE_ARITHMETIC", script_exit_code=1,
                       failure={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
    payload = json.dumps(receipt, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    print(payload, end="", flush=True)
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
