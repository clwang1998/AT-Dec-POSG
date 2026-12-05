"""Cloud CPU arithmetic/schema verification; no simulation, data files or pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess


PASS = "PASS_G3_DEVELOPMENT_VARIANCE_SYNTHETIC_ONLY"
FAIL = "FAIL_G3_DEVELOPMENT_VARIANCE_SYNTHETIC_ONLY"


def _assert(condition, label):
    if not condition:
        raise ValueError(label)


def _near(value, expected, label):
    _assert(math.isclose(value, expected, abs_tol=1e-9, rel_tol=0.0),
            f"{label}: expected {expected}, got {value}")


def _reject(call, kwargs, message):
    try:
        call(**kwargs)
    except ValueError as exc:
        _assert(message in str(exc), f"wrong rejection: {exc}")
        return str(exc)
    raise ValueError(f"invalid input was accepted: expected rejection containing {message!r}")


def _digest(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _checks(estimate):
    d0, d1 = _digest("synthetic arithmetic column 0"), _digest("synthetic arithmetic column 1")
    pair_manifest = _digest("synthetic arithmetic ordered training-pair manifest")
    hashes = [[d0, d1], [d0, d1]]
    common = dict(wins_a=[[0, 0], [1, 1]], wins_b=[[0, 1], [0, 1]],
                  deal_hashes_a=hashes, deal_hashes_b=hashes, split="generated-dev-only")
    paired_opts = dict(common, design="paired", paired_training_manifest_sha256=pair_manifest)
    paired = estimate(**paired_opts)
    paired_terms = paired["paired_contrast"]
    _near(paired["grand_contrast_pp"], 0.0, "paired contrast")
    for term, expected in (("training_seed", 5000.0), ("deal", 5000.0),
                           ("seed_by_deal_interaction", 0.0)):
        _near(paired_terms[term]["raw_variance_pp2"], expected, "paired " + term)
        _near(paired_terms[term]["projected_sd_pp"], math.sqrt(expected), "paired sd " + term)

    independent = estimate(**common, design="independent")
    _near(independent["grand_contrast_pp"], 0.0, "independent contrast")
    _near(independent["arm_a"]["training_seed"]["raw_variance_pp2"], 5000.0, "independent arm A seed")
    _near(independent["arm_b"]["training_seed"]["raw_variance_pp2"], 0.0, "independent arm B seed")
    _near(independent["independent_contrast"]["shared_deal_contrast"]["raw_variance_pp2"],
          5000.0, "independent common deal contrast")

    checker = estimate(**dict(common, wins_a=[[0, 1], [1, 0]], wins_b=[[0, 0], [0, 0]]),
                       design="independent")
    _near(checker["grand_contrast_pp"], 50.0, "checkerboard contrast")
    _near(checker["arm_a"]["seed_by_deal_interaction"]["raw_variance_pp2"],
          10000.0, "checkerboard arm A interaction")
    _near(checker["independent_contrast"]["interaction_correction_arm_a_pp2"],
          5000.0, "checkerboard common-deal variance correction")
    for component in (checker["arm_a"]["training_seed"],
                      checker["independent_contrast"]["shared_deal_contrast"]):
        _near(component["raw_variance_pp2"], -5000.0, "checkerboard raw negative variance")
        _near(component["projected_variance_pp2"], 0.0, "checkerboard nonnegative projection")
        _assert(component["raw_estimate_negative"] is True, "missing raw-negative flag")

    for result in (paired, independent, checker):
        _assert(result["n_below_prespecified_exploratory_cutoff"] is True,
                "the arithmetic fixture cannot be confirmatory")
        _assert(result["status"] == "DEVELOPMENT_ONLY_NO_CONFIRMATORY_RELEASE", "incorrect release status")

    rejected = {
        "reordered_deal_within_arm": _reject(
            estimate, dict(paired_opts, deal_hashes_b=[[d0, d1], [d1, d0]]), "row-level deals"),
        "reordered_deals_across_arms": _reject(
            estimate, dict(paired_opts, deal_hashes_b=[[d1, d0], [d1, d0]]), "order differ between arms"),
        "missing_pairing_manifest": _reject(
            estimate, dict(paired_opts, paired_training_manifest_sha256=None), "predeclared training manifest"),
        "invalid_split_marker": _reject(
            estimate, dict(paired_opts, split="arithmetic-fixture-wrong-marker"), "generated-dev-only"),
    }
    return {"passed": ["paired_crossed_components", "independent_crossed_components",
                       "checkerboard_negative_projection", "exploratory_cutoff", *rejected],
            "rejections": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", required=True, choices=("grok", "codex"))
    parser.add_argument("--expected-commit", required=True, help="full lowercase source commit SHA-1")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        parser.error("--expected-commit must be a full 40-character lowercase commit SHA-1")
    receipt = {
        "status": FAIL,
        "schema": "g3-development-variance-arithmetic-check-v1",
        "provider_declared": args.cloud_provider,
        "expected_commit": args.expected_commit,
        "git_commit": None,
        "device": "cpu",
        "platform": platform.system(),
        "python": platform.python_version(),
        "simulator_invoked": False,
        "data_files_read": 0,
        "real_deals_used": 0,
        "claim": "synthetic arithmetic and validation only; never release or precision evidence",
    }
    try:
        _assert(receipt["platform"] == "Linux", "run only on approved Linux cloud CPU")
        root = Path(__file__).resolve().parents[3]
        head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=root,
                              check=True, capture_output=True, text=True, timeout=10).stdout.strip()
        receipt["git_commit"] = head
        _assert(head == args.expected_commit, "source commit differs from expected commit")
        import numpy
        from development_variance import estimate_development_variance

        receipt["numpy"] = numpy.__version__
        receipt["checks"] = _checks(estimate_development_variance)
        receipt["status"] = PASS
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0 if receipt["status"] == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
