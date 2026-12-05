"""Cloud CPU only: finite synthetic checks of the private-side-information bounds.

No old verifier, game simulator, datasets, weights, or decks are used. The
numerical LP checks are independent of the bound; exact rational witnesses
and elementary upper certificates handle the two four-state examples.
"""
from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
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
SCHEMA = "e1-private-side-information-verifier-v1"
TOL = 1e-7


def need(ok, why):
    if not ok:
        raise AssertionError(why)


def qtext(value):
    return str(Q(value))


def prob_rows(rows):
    """Convert (state, teammate clue, opponent clue, rational mass) records."""
    k = 1 + max(z for z, _, _, _ in rows)
    joint = tuple((z, x, y, Q(p)) for z, x, y, p in rows)
    need(all(p > 0 for _, _, _, p in joint) and sum(p for _, _, _, p in joint) == 1 and
         {z for z, _, _, _ in rows} == set(range(k)), "invalid synthetic joint law")
    return k, joint


def accuracy(masses):
    return sum(max(v.values()) for v in masses.values())


def bayes_witness(k, joint, channel, observe):
    """Independent exact arithmetic of joint (observed context, state) tables."""
    table_x, table_y = {}, {}
    alignment = Q(0)
    for z, x, y, p in joint:
        for signal, c in enumerate(channel[z]):
            if not c:
                continue
            amount = p*c
            alignment += amount if signal == z else 0
            for table, clue in ((table_x, x), (table_y, y)):
                key = (clue, signal) if observe else (clue,)
                values = table.setdefault(key, {state: Q(0) for state in range(k)})
                values[z] += amount
    return alignment, accuracy(table_x), accuracy(table_y)


def payoff(terms, weights):
    q, bt, bo = terms
    c, a, b = weights
    return c*q + a*bt - b*bo


def deterministic(k, signals):
    return tuple(tuple(Q(s == column) for column in range(k)) for s in signals)


def baselines(k, joint, weights):
    state = [sum(p for zz, _, _, p in joint if zz == z) for z in range(k)]
    truth = deterministic(k, range(k))
    q0, bt, bo = bayes_witness(k, joint, truth, observe=False)
    need(q0 == 1, "truthful hidden-action witness did not align")
    c, a, b = weights
    m = max(state)
    truth_net = a*(1-bt) - b*(1-bo)
    pool_net = -c*(1-m)
    upper = a*(1-bt) - min(b, c)*(1-bo)
    return payoff((q0, bt, bo), weights), bt, bo, m, max(truth_net, pool_net), upper


def clue_marginals(k, joint, axis):
    seen = sorted({row[axis] for row in joint})
    return tuple(tuple(sum(row[3] for row in joint if row[0] == z and row[axis] == clue)
                       for z in range(k)) for clue in seen)


def rule_vectors(np, k, clue_joint, visible):
    """One linear success-probability vector for each pure complete decoder."""
    sig = k if visible else 1
    # Candidate rules include actions at zero-probability contexts, harmless.
    out = []
    for guesses in product(range(k), repeat=len(clue_joint)*sig):
        v = np.zeros((k, k), dtype=np.float64)
        for i, row in enumerate(clue_joint):
            for s in range(sig):
                z = guesses[i*sig+s]
                if visible:
                    v[z, s] += float(row[z])
                else:
                    v[z, :] += float(row[z])
        out.append(v.ravel())
    return np.stack(out)


def solve_lp(np, linprog, k, joint, weights, visible):
    # Sender variables are K[Z,S] and an unrestricted worst-case payoff t.
    # For each fixed teammate rule, constraints t <= payoff versus each pure
    # opponent rule. A random teammate rule cannot improve the best response
    # for a fixed K: teammate accuracy is additive and invisible to opponent.
    c, a, b = map(float, weights)
    equality = np.zeros((k, k*k+1))
    for z in range(k):
        equality[z, z*k:(z+1)*k] = 1.
    rhs = np.ones(k)
    objective = np.r_[np.zeros(k*k), -1.]
    state = [sum(p for zz, _, _, p in joint if zz == z) for z in range(k)]
    alignment = np.diag(state).astype(np.float64).ravel()
    team = rule_vectors(np, k, clue_marginals(k, joint, 1), visible)
    opp = rule_vectors(np, k, clue_marginals(k, joint, 2), visible)
    # Deduplicate only payoff-equivalent constraints; do not sample rules.
    constraints = np.unique(b*opp, axis=0)
    guesses = np.unique(a*team, axis=0)
    values, best = None, None
    for guess in guesses:
        aub = np.column_stack((constraints-c*alignment-guess, np.ones(len(constraints))))
        result = linprog(objective, A_ub=aub, b_ub=np.zeros(len(constraints)), A_eq=equality, b_eq=rhs,
                         bounds=[(0., 1.)]*(k*k)+[(None, None)], method="highs")
        need(result.success and result.x is not None and np.isfinite(result.x).all(), "finite-game LP did not solve")
        if values is None or result.x[-1] > values:
            values, best = float(result.x[-1]), result.x[:-1].reshape(k, k).copy()

    def rational_rounding(row):
        bounded = [Q(float(max(0., min(1., v)))).limit_denominator(1_000_000) for v in row]
        total = sum(bounded)
        need(total > 0 and abs(float(total)-1.) <= TOL, "LP witness row not stochastic")
        return tuple(v/total for v in bounded)

    channel = tuple(rational_rounding(row) for row in best)
    terms = bayes_witness(k, joint, channel, observe=visible)
    need(abs(values - float(payoff(terms, weights))) <= TOL, "LP optimum not reproduced by Bayes on its witness")
    return {"value": values, "team_rules_enumerated": len(team), "opponent_rules_enumerated": len(opp),
            "linear_programs_solved": len(guesses), "unique_opponent_constraints": len(constraints),
            "best_channel_rationalized": [[qtext(v) for v in row] for row in channel],
            "best_witness_alignment_team_bayes_opponent_bayes": [qtext(v) for v in terms]}


def tiny_cases(np, linprog):
    # Deliberately skewed/stochastic clues. The ternary case has a
    # binary team clue; adversary's clue is a deterministic coarsening.
    binary = [(0, 0, 0, "1/2"), (0, 1, 0, "1/8"), (0, 1, 1, "1/8"), (1, 0, 1, "1/4")]
    ternary = [(0, 0, 0, "1/3"), (0, 1, 0, "1/6"), (1, 0, 0, "1/6"),
               (1, 1, 0, "1/6"), (2, 1, 1, "1/6")]
    examples = (("binary_beta_below_c", binary, (3, 2, 1)),
                ("binary_beta_equals_c", binary, (2, 1, 2)),
                ("binary_beta_above_c", binary, (1, 1, 4)),
                ("ternary_asymmetric_beta_above_c", ternary, (1, 2, 3)))
    out = {}
    for name, rows, weights in examples:
        k, joint = prob_rows(rows)
        exact = baselines(k, joint, weights)
        hidden, public = [solve_lp(np, linprog, k, joint, weights, visible) for visible in (False, True)]
        delta = public["value"] - hidden["value"]
        hidden_pred, bt, bo, m, lo, hi = exact
        need(abs(hidden["value"] - float(hidden_pred)) <= TOL and float(lo)-TOL <= delta <= float(hi)+TOL,
             f"{name}: LP violates the hidden value or proven range")
        c, a, b = weights
        if b <= c:
            truth = deterministic(k, range(k))
            need(lo == hi and abs(delta-float(lo)) <= TOL and
                 abs(public["value"]-float(payoff(bayes_witness(k, joint, truth, True), weights))) <= TOL,
                 f"{name}: exact low-disclosure-cost formula or truth witness failed")
        out[name] = {"state_action_cardinality": k, "c_alpha_beta": weights,
                     "joint_state_team_clue_opponent_clue_mass": [[z, x, y, qtext(p)] for z, x, y, p in joint],
                     "m": qtext(m), "b_team": qtext(bt), "b_opponent": qtext(bo), "hidden_expected": qtext(hidden_pred),
                     "net_lower": qtext(lo), "net_upper": qtext(hi), "net_lp": delta, "hidden_lp": hidden,
                     "public_lp": public, "verified_exact_beta_le_c": b <= c}
    return out


def four_state_certificates():
    # Z enumerates (U,W) as 00,01,10,11. U/W are fair and independent.
    w = (Q(1), Q(2), Q(4))
    k = 4
    truth = deterministic(k, range(k))
    complement = prob_rows([(2*u+y, y, u, "1/4") for u, y in product(range(2), repeat=2)])[1]
    redundant = prob_rows([(2*u+y, y, y, "1/4") for u, y in product(range(2), repeat=2)])[1]
    entries = {}
    for name, joint, sends in (("complementary", complement, (0, 0, 2, 2)),
                               ("redundant", redundant, (0, 1, 0, 1))):
        hidden = bayes_witness(k, joint, truth, observe=False)
        h, bt, bo, _, _, _ = baselines(k, joint, w)
        need(hidden == (1, Q(1, 2), Q(1, 2)) and bt == bo == Q(1, 2) and h == 0,
             "common hidden value did not reproduce with matching baseline accuracies")
        witness = bayes_witness(k, joint, deterministic(k, sends), observe=True)
        c, a, b = w
        if name == "complementary":
            need(witness == (Q(1, 2), 1, Q(1, 2)), "complementary rational Bayes table mismatch")
            # Verify both breakpoints and the kink of the valid upper
            # envelope, rather than invoking the implementation of bounds.
            endpoints = (Q(0), bo, Q(1))
            scores = [c*q+a-b*max(q, bo) for q in endpoints]
            explanation = "teammate accuracy <=1 and opponent accuracy >=max(b_opponent, alignment); affine by segment"
        else:
            need(witness == (Q(1, 2), Q(1, 2), Q(1, 2)), "redundant rational Bayes table mismatch")
            need(bayes_witness(k, joint, truth, observe=True) == (1, 1, 1), "redundant high endpoint mismatch")
            endpoints = (bt, Q(1))
            scores = [(c+a-b)*p for p in endpoints]
            explanation = "same (clue,signal) means same Bayes p; copying signal gives alignment<=p; p in [1/2,1]"
        upper = max(scores)
        attained = payoff(witness, w)
        need(attained == upper and attained-h == (Q(1, 2) if name == "complementary" else -Q(1, 2)),
             "four-state exact upper not attained with claimed sign")
        entries[name] = {"hidden": qtext(h), "public_exact": qtext(attained), "net_exact": qtext(attained-h),
                         "witness_send_by_state_00_01_10_11": sends,
                         "b_team": qtext(bt), "b_opponent": qtext(bo),
                         "witness_alignment_team_bayes_opponent_bayes": [qtext(v) for v in witness],
                         "upper_candidate_endpoints": [qtext(v) for v in endpoints], "upper_endpoint_rewards": [qtext(v) for v in scores],
                         "upper_certificate_scope": explanation, "numeric_linear_programs_solved": 0}
    return entries


def run(receipt, expected):
    head = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True, timeout=8).strip()
    receipt["git_commit"] = head
    need(head == expected, "wrong cloud checkout commit")
    # Verify the actual source-only checkout. The unpublished manuscript is
    # deliberately kept out of remote branches; link its local version to the
    # verifier and original receipt in the experiment ledger.
    sources = [Path(__file__).resolve()]
    for path in sources:
        committed = subprocess.check_output(["git", "show", f"{head}:{path.relative_to(ROOT)}"], cwd=ROOT, timeout=8)
        need(path.read_bytes() == committed, f"changed pinned source: {path.name}")
    receipt["source_sha256"] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources}
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    import numpy as np
    import scipy
    from scipy.optimize import linprog

    receipt["runtime"] = {"os": platform.platform(), "python": platform.python_version(),
                          "numpy": np.__version__, "scipy": scipy.__version__, "device": "cpu"}
    receipt["four_state_rational_certificates"] = four_state_certificates()
    receipt["tiny_lp_cases"] = cases = tiny_cases(np, linprog)
    receipt["lp_total"] = sum(r[key]["linear_programs_solved"] for r in cases.values() for key in ("hidden_lp", "public_lp"))


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--cloud-provider", required=True, choices=("codex", "grok"))
    ap.add_argument("--expected-commit", required=True)
    ap.add_argument("--output", type=Path, help="optional exclusive raw JSON directly under /tmp")
    args = ap.parse_args()
    if platform.system() != "Linux" or re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        ap.error("requires designated Linux cloud CPU and expected full commit SHA")
    if args.output is not None and args.output.parent.resolve() != Path("/tmp").resolve():
        ap.error("--output must be directly under /tmp")
    receipt = {"schema": SCHEMA, "provider": args.cloud_provider, "expected_commit": args.expected_commit,
               "scope": "finite synthetic Proposition 2 checks only; not a general proof or training result",
               "numeric_tolerance": TOL, "prior_verifier_run": False, "simulation_or_data_read": False}
    try:
        run(receipt, args.expected_commit)
        receipt.update(status="PASS_PRIVATE_SIDE_INFO_FINITE_CHECK", script_exit_code=0)
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc(file=sys.stderr)
        receipt.update(status="FAIL_PRIVATE_SIDE_INFO_FINITE_CHECK", script_exit_code=1,
                       failure={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
    raw = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(raw)
    print(raw, end="", flush=True)
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
