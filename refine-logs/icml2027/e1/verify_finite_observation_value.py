"""New E1 multiclass support check; cloud CPU only, no simulator or old audit.

For each pure receiver rule, a linear program chooses the full stochastic
encoder subject to every pure opponent response. Exact Fraction calculations
independently evaluate endpoint encoders and the separate skew/secret witnesses.
This checks specified finite instances, not every prior or a theorem proof.
"""

from __future__ import annotations

import argparse
from fractions import Fraction as F
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
from time import monotonic


PASS = "PASS_E1_MULTICLASS_FINITE_SUPPORT_ONLY"
FAIL = "FAIL_E1_MULTICLASS_FINITE_SUPPORT_ONLY"
TOLERANCE = 1e-8


def require(ok, why):
    if not ok:
        raise ValueError(why)


def textfrac(x):
    return str(F(x))


def cases():
    binary = (F(1, 2), F(1, 2))
    uniform = (F(1, 3),)*3
    skew = (F(3, 5), F(3, 10), F(1, 10))
    degenerate = (F(0), F(1), F(0))
    return (
        ("binary_uniform_positive", binary, F(3), F(2), F(1)),
        ("binary_uniform_negative_truthful", binary, F(3), F(1), F(2)),
        ("binary_uniform_negative_pool", binary, F(3), F(1), F(8)),
        ("ternary_uniform_positive", uniform, F(2), F(3), F(1)),
        ("ternary_uniform_negative_truthful", uniform, F(3), F(1), F(2)),
        ("ternary_uniform_negative_pool", uniform, F(3), F(1), F(6)),
        ("ternary_uniform_threshold", uniform, F(3), F(1), F(4)),
        ("ternary_skew_positive", skew, F(2), F(5, 2), F(1, 2)),
        ("ternary_skew_negative_pool", skew, F(3), F(1), F(8)),
        ("ternary_skew_threshold", skew, F(3), F(1), F(4)),
        ("ternary_degenerate_no_information_gain", degenerate, F(3), F(2), F(8)),
    )


def exact_scores(prior, encoder):
    states = range(len(prior))
    require(all(sum(weights) == 1 and all(w >= 0 for w in weights) for weights in encoder),
            "illegal exact encoder")
    joint = tuple(tuple(prior[z]*encoder[z][s] for s in states) for z in states)
    q = sum(joint[z][z] for z in states)
    acc = sum(max(joint[z][s] for z in states) for s in states)
    return q, acc, joint


def exact_reference(prior, c, alpha, beta, observe_receiver, observe_opponent):
    k = len(prior)
    mode = prior.index(max(prior))
    truth = tuple(tuple(F(z == s) for s in range(k)) for z in range(k))
    pool = tuple(tuple(F(s == mode) for s in range(k)) for _ in range(k))
    m = prior[mode]
    endpoints = {}
    for name, encoder in (("truthful", truth), ("constant_prior_mode", pool)):
        q, acc, _ = exact_scores(prior, encoder)
        reward = c*q + alpha*(acc if observe_receiver else m) - beta*(acc if observe_opponent else m)
        endpoints[name] = (q, acc, reward)
    formula = (1-observe_receiver)*alpha*m - (1-observe_opponent)*beta*m
    slope = c+observe_receiver*alpha-observe_opponent*beta
    formula += max(slope, slope*m)
    require(formula == max(entry[2] for entry in endpoints.values()), "exact endpoints disagree with formula")
    return formula, {name: {"action_correct": textfrac(values[0]), "informed_bayes_correct": textfrac(values[1]),
                            "value": textfrac(values[2])} for name, values in endpoints.items()}


def pure_rules(k, informed):
    if informed:
        return tuple(itertools.product(range(k), repeat=k))
    return tuple((label,)*k for label in range(k))


def solve_cell(np, linprog, prior, c, alpha, beta, i, j, deadline):
    k = len(prior)
    p = np.asarray(prior, dtype=float)
    states = np.arange(k)[:, None]
    signals = np.arange(k)[None, :]
    action_term = float(c)*(states == signals)
    opponents = pure_rules(k, j)
    guesses_k = np.asarray(opponents)[:, None, :]
    opp_term = float(beta)*(guesses_k == states[None, :, :])
    eq = np.zeros((k, k*k+1), dtype=float)
    for z in range(k):
        eq[z, z*k:(z+1)*k] = 1
    obj = np.zeros(k*k+1, dtype=float)
    obj[-1] = -1
    outcomes = []
    receivers = pure_rules(k, i)
    for receiver in receivers:
        remain = deadline - monotonic()
        require(remain > 0, "cloud verification time cap reached")
        r_term = float(alpha)*(states == np.asarray(receiver)[None, :])
        payoff = p[None, :, None]*(action_term[None, :, :] + r_term[None, :, :] - opp_term)
        table = payoff.reshape(len(opponents), k*k)
        inequalities = np.column_stack((-table, np.ones(len(opponents))))
        out = linprog(obj, A_ub=inequalities, b_ub=np.zeros(len(opponents)),
                      A_eq=eq, b_eq=np.ones(k), bounds=[(0, 1)]*(k*k)+[(None, None)],
                      method="highs", options={"time_limit": max(.001, remain)})
        require(out.success, f"HiGHS rejected receiver rule {receiver}: {out.message}")
        witness = out.x[:-1]
        v = float(out.x[-1])
        residual = max(float(np.max(np.abs(eq @ out.x - 1))), abs(float((table @ witness).min()) - v),
                       max(0., float(-witness.min())), max(0., float(witness.max() - 1)))
        require(residual <= TOLERANCE, f"LP witness residual {residual} exceeds tolerance")
        outcomes.append((v, receiver, witness, residual))
    v, receiver, witness, residual = max(outcomes, key=lambda item: item[0])
    return {"value": v, "pure_receiver_rules": len(receivers), "pure_opponent_rules": len(opponents),
            "winning_receiver_rule": list(receiver), "encoder_witness": witness.reshape(k, k).tolist(),
            "winning_witness_residual": residual, "max_lp_witness_residual": max(item[3] for item in outcomes)}


def skew_counterexample():
    # Skewed supported prior: sender changes the posterior without changing
    # receiver/opponent's best achievable 0–1 accuracy.
    prior = (F(4, 5), F(1, 5))
    encoder = ((F(3, 4), F(1, 4)), (F(0), F(1)))
    q, acc, joint = exact_scores(prior, encoder)
    p_signal = sum(row[1] for row in joint)
    posterior = joint[1][1] / p_signal
    cov = joint[1][1] - prior[1]*p_signal
    c, alpha, beta = F(1), F(1), F(4)
    val = c*q + (alpha-beta)*acc
    optimum, _ = exact_reference(prior, c, alpha, beta, 1, 1)
    require(q == acc == F(4, 5) and posterior == F(1, 2) and cov == F(3, 25) and val == optimum,
            "non-pooling optimum witness differs from exact reference")
    return {"prior": list(map(textfrac, prior)), "encoder": [list(map(textfrac, row)) for row in encoder],
            "action_correct": textfrac(q), "informed_bayes_correct": textfrac(acc),
            "minority_class_posterior_given_minority_signal": textfrac(posterior),
            "indicator_covariance": textfrac(cov), "public_value": textfrac(val),
            "strict_negative_payoff_slope": textfrac(c+alpha-beta),
            "deduction": "Posterior changes at positive-probability signal, so not independent and not confidential."}


def secret_counterexample():
    # Same public codebook; the independent uniform key is unknown to the
    # opponent but provided to both teammates before play.
    c, alpha, beta = F(1), F(2), F(4)
    prior = (F(1, 2),)*2
    public_joint = {(z, s): F(0) for z, s in itertools.product(range(2), repeat=2)}
    action_correct = teammate_correct = F(0)
    for z, key in itertools.product(range(2), repeat=2):
        s = z ^ key
        public_joint[z, s] += F(1, 4)
        action_correct += F(s == z, 4)
        teammate_correct += F((s ^ key) == z, 4)
    opponent_correct = sum(max(public_joint[z, s] for z in range(2)) for s in range(2))
    key_value = c*action_correct + alpha*teammate_correct - beta*opponent_correct
    # The independent upper bound uses informed teammate accuracy ≤ 1 and
    # opponent accuracy ≥ max(q,1/2); truth and OTP attain its endpoints.
    key_bound = alpha + max(c-beta, (c-beta)/2)
    base, _ = exact_reference(prior, c, alpha, beta, 0, 0)
    no_key, _ = exact_reference(prior, c, alpha, beta, 1, 1)
    require(all(x == F(1, 4) for x in public_joint.values()) and
            key_value == key_bound and (no_key-base, key_value-base) == (-F(1, 2), F(1, 2)),
            "shared secret XOR sign reversal witness failed")
    return {"c_alpha_beta": list(map(textfrac, (c, alpha, beta))), "V00": textfrac(base),
            "no_key_V11": textfrac(no_key), "secret_key_V11": textfrac(key_value),
            "no_key_net": textfrac(no_key-base), "secret_key_net": textfrac(key_value-base),
            "action_correct": textfrac(action_correct), "teammate_correct": textfrac(teammate_correct),
            "opponent_correct": textfrac(opponent_correct), "independent_value_upper_bound": textfrac(key_bound)}


def verify(np, linprog, deadline):
    checks, lp_count, max_disagreement, max_residual = [], 0, 0., 0.
    for name, prior, c, alpha, beta in cases():
        require(len(prior) >= 2 and sum(prior) == 1 and min(prior) >= 0
                and c > 0 and alpha >= 0 and beta >= 0, "invalid finite test profile")
        cells, exact = {}, {}
        for i, j in itertools.product((0, 1), repeat=2):
            key = f"V{i}{j}"
            ref, endpoints = exact_reference(prior, c, alpha, beta, i, j)
            numerical = solve_cell(np, linprog, prior, c, alpha, beta, i, j, deadline)
            error = abs(numerical["value"] - float(ref))
            require(error <= TOLERANCE, f"{name} {key} differs from exact endpoints: {error}")
            cells[key] = {"reference_exact": textfrac(ref), "endpoint_checks_exact": endpoints,
                          "abs_lp_minus_exact": error, **numerical}
            exact[key] = ref
            lp_count += numerical["pure_receiver_rules"]
            max_disagreement = max(max_disagreement, error)
            max_residual = max(max_residual, numerical["max_lp_witness_residual"])
        net = exact["V11"] - exact["V00"]
        m = max(prior)
        team_gain = exact["V10"] - exact["V00"]
        opponent_cost = exact["V10"] - exact["V11"]
        require(net == (1-m)*max(alpha-beta, -c) == team_gain - opponent_cost,
                "incorrect exact net or routing decomposition")
        require(team_gain == (1-m)*alpha and opponent_cost == (1-m)*min(beta, c+alpha),
                "incorrect exact one-side routing contrasts")
        checks.append({"profile": name, "prior": list(map(textfrac, prior)), "m": textfrac(m),
                       "c_alpha_beta": list(map(textfrac, (c, alpha, beta))), "cells": cells,
                       "public_net_exact": textfrac(net), "team_gain_exact": textfrac(team_gain),
                       "opponent_cost_exact": textfrac(opponent_cost)})
    return {"cases": checks, "finite_payoff_cells": 4*len(checks), "linear_programs": lp_count,
            "max_lp_minus_exact": max_disagreement, "max_lp_witness_residual": max_residual,
            "nonpooling_skew_profile_exact": skew_counterexample(),
            "hidden_shared_key_profile_exact": secret_counterexample()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("codex", "grok"), required=True)
    parser.add_argument("--expected-commit", required=True, help="full lowercase source commit SHA-1")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        parser.error("--expected-commit must be a full 40-character lowercase commit SHA-1")
    started = monotonic()
    receipt = {"schema": "e1-multiclass-observation-value-support-v1", "status": FAIL,
               "provider_declared": args.cloud_provider, "device": "cpu", "git_commit": None,
               "expected_commit": args.expected_commit, "platform": platform.system(),
               "python": platform.python_version(), "simulation_or_data_reads": 0,
               "old_e1_invoked": False, "tolerance": TOLERANCE,
               "purpose": "independent LP and exact witness checks on finite examples, not a theorem proof"}
    try:
        require(receipt["platform"] == "Linux", "only execute on approved Linux cloud CPU")
        root = Path(__file__).resolve().parents[3]
        receipt["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root, timeout=8,
            check=True, capture_output=True, text=True).stdout.strip()
        require(receipt["git_commit"] == args.expected_commit, "source commit does not match expectation")
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        import numpy as np
        import scipy
        from scipy.optimize import linprog

        receipt.update(numpy=np.__version__, scipy=scipy.__version__, cpu_thread_env=1)
        receipt.update(verify(np, linprog, deadline=started+105.0))
        receipt["status"] = PASS
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    runtime = monotonic() - started
    receipt["elapsed_seconds"] = round(runtime, 6) if math.isfinite(runtime) else None
    print(json.dumps(receipt, separators=(",", ":"), sort_keys=True, allow_nan=False))
    return 0 if receipt["status"] == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
