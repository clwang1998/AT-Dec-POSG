"""Read exact approved online G2 development receipts; never fit or release.

Register the SHA-256 of the pre-outcome JSON design outside this program, before
the first online job. Its required schema is ``g3-g2-online-preoutcome-design-v1``,
``split`` is ``generated-dev-only``, ``runner_schema`` is the producer schema,
and it specifies ``producer_commit`` (full SHA), ``target_environment_decisions``
(10000), ``paired_dmc_training`` and ``independent_h_dmc_training`` (both true),
and ``groups`` in planned order. Each group contains ``seed_group`` (0/1/2) and
the runner's complete ``seed_plan`` for ``h_family`` and ``dmc_family``.

Once exact receipts are approved for reading, record a separate approval JSON:
``{"schema":"g3-g2-online-receipt-approval-v1","split":"generated-dev-only",
"design_sha256":"…","receipts":[{"seed_group":0,"sha256":"…"},…]}``.
Supply its independently known ``--approval-sha256``, plus the independently
recorded ``--design-sha256``, and the exact receipt paths in the approved order.
A consecutive prefix of registered groups is valid for staged reporting.
The hashes pin bytes, not approval authority, timestamps, split isolation or
the truth of runner assertions. The operator must verify those separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re


DESIGN_SCHEMA = "g3-g2-online-preoutcome-design-v1"
APPROVAL_SCHEMA = "g3-g2-online-receipt-approval-v1"
RUNNER_SCHEMA = "g2-bounded-common32-online-dev-v1"
REPORT_SCHEMA = "g3-g2-online-development-variance-report-v1"
DEV_SPLIT = "generated-dev-only"
TARGET = 10_000
UPDATES = 153
BATCH = 32
VALIDATION_DEALS = 48
VALIDATION_BASE = 2_711_090_000
DEALER_WIDTH = 20_000
ARMS = {"h": "h_family", "p0": "h_family", "dmc_a": "dmc_family", "dmc_ab": "dmc_family"}
FAMILIES = ("h_family", "dmc_family")
SEED_KEYS = ("dealer_base", "init_seed", "torch_seed", "replay_seed", "exploration_seed")
MAX_INPUT_BYTES = 4 * 1024 * 1024


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _hash(value, length=64):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def _number(value, lo=0.0, *, strict=False):
    return type(value) in (int, float) and math.isfinite(value) and (value > lo if strict else value >= lo)


def _int(value, lower=0):
    return type(value) is int and value >= lower


def _keys(obj, required, label):
    _require(type(obj) is dict and set(required) <= obj.keys(), f"missing or invalid {label}")


def _json_pairs(pairs):
    obj = {}
    for key, value in pairs:
        _require(key not in obj, "duplicate JSON object key")
        obj[key] = value
    return obj


def _forbid_json_constant(value):
    raise ValueError(f"nonfinite JSON literal: {value}")


def _canonical(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read_approved(path, expected, label):
    _require(_hash(expected), f"invalid pinned SHA-256 for {label}")
    _require(path.is_file(), f"missing {label}")
    with path.open("rb") as handle:
        raw = handle.read(MAX_INPUT_BYTES + 1)
    _require(0 < len(raw) <= MAX_INPUT_BYTES, f"{label} is empty or exceeds the size cap")
    _require(_sha(raw) == expected, f"{label} is not the exact approved artifact")
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_json_pairs,
                        parse_constant=_forbid_json_constant)
    _require(type(parsed) is dict, f"{label} is not a JSON object")
    _canonical(parsed)  # also rejects a JSON exponent whose decoded float overflows.
    return parsed


def _design_groups(design):
    _keys(design, ("schema", "split", "runner_schema", "producer_commit", "target_environment_decisions",
                   "paired_dmc_training", "independent_h_dmc_training", "groups"), "design fields")
    _require(design["schema"] == DESIGN_SCHEMA and design["split"] == DEV_SPLIT
             and design["runner_schema"] == RUNNER_SCHEMA, "unsupported or nondevelopment design")
    _require(_hash(design["producer_commit"], 40) and design["target_environment_decisions"] == TARGET
             and design["paired_dmc_training"] is True and design["independent_h_dmc_training"] is True,
             "unapproved producer, target or training design")
    groups = design["groups"]
    _require(type(groups) is list and 1 <= len(groups) <= 3, "need one to three preregistered groups")
    used = {key: set() for key in SEED_KEYS}
    indexed = {}
    for i, row in enumerate(groups):
        _keys(row, ("seed_group", "seed_plan"), "registered group")
        _require(_int(row["seed_group"]) and row["seed_group"] == i, "registered groups must be ordered from 0")
        plan = row["seed_plan"]
        _require(type(plan) is dict and set(plan) == set(FAMILIES), "need exact registered training families")
        for offset, family in enumerate(FAMILIES):
            seeds = plan[family]
            _require(type(seeds) is dict and set(seeds) == set(SEED_KEYS), "incomplete registered seed plan")
            index = 2*i + offset
            start = 27_111_001 + 16*index
            expected = dict(zip(SEED_KEYS, (2_711_100_000 + DEALER_WIDTH*index,
                                            start, start+1, start+2, start+3)))
            _require(seeds == expected, "registered seeds differ from the frozen runner's disjoint plan")
            for key in SEED_KEYS:
                value = seeds[key]
                _require(_int(value) and value < 2**32 and value not in used[key],
                         f"invalid or reused {key} across registered training families/groups")
                used[key].add(value)
        indexed[i] = plan
    return indexed


def _approved_receipts(approval, design_digest, expected_count, registered_groups):
    _keys(approval, ("schema", "split", "design_sha256", "receipts"), "receipt approval")
    _require(approval["schema"] == APPROVAL_SCHEMA and approval["split"] == DEV_SPLIT
             and approval["design_sha256"] == design_digest, "wrong development approval or pre-outcome design")
    entries = approval["receipts"]
    _require(type(entries) is list and 1 <= len(entries) == expected_count <= len(registered_groups),
             "missing or surplus approved receipt sources")
    hashes = set()
    for i, entry in enumerate(entries):
        _keys(entry, ("seed_group", "sha256"), "approved source")
        _require(_int(entry["seed_group"]) and entry["seed_group"] == i
                 and _hash(entry["sha256"]) and entry["sha256"] not in hashes,
                 "approved receipt groups must be ordered, unique and a registered prefix")
        hashes.add(entry["sha256"])
    return entries


def _win_vector(validation, arm):
    _keys(validation, ("deals", "farmer_wp", "trajectory_sha256"), "validation for " + arm)
    deals = validation["deals"]
    _require(type(deals) is list and len(deals) == VALIDATION_DEALS, "need 48 complete matched development deals")
    keys, wins = [], []
    for outcome in deals:
        _keys(outcome, ("deal_id", "initial_sha256", "utility", "decisions"), "outcome for " + arm)
        digest, deal_id, utility = outcome["initial_sha256"], outcome["deal_id"], outcome["utility"]
        _require(_int(deal_id, VALIDATION_BASE) and deal_id < VALIDATION_BASE + 10_000
                 and _hash(digest) and type(utility) in (int, float) and utility in (-1, 1)
                 and _int(outcome["decisions"], 1), "invalid nonterminal or unkeyed outcome for " + arm)
        keys.append((deal_id, digest))
        wins.append(int(utility > 0))
    _require(len({key[0] for key in keys}) == len(keys) and len({key[1] for key in keys}) == len(keys)
             and all(left[0] < right[0] for left, right in zip(keys, keys[1:])),
             "missing, duplicate or reordered validation keys")
    _require(_number(validation["farmer_wp"]) and abs(validation["farmer_wp"] - sum(wins)/len(wins)) <= 1e-12
             and _hash(validation["trajectory_sha256"]), "validation wins do not reproduce runner aggregates")
    return keys, wins


def _validate_arm(data, name):
    label = "runner arm " + name
    _keys(data, ("training", "validation", "seed_family", "resources", "initial_model",
                 "training_deal_keys_sha256", "checkpoint"), label)
    _require(data["seed_family"] == ARMS[name] and _hash(data["training_deal_keys_sha256"]),
             "invalid family or training deal identity for " + name)
    tr = data["training"]
    _keys(tr, ("environment_decisions", "learner_updates", "optimizer_steps", "started_deals",
               "sampled_replay_rows_with_reuse"), "training budget for " + name)
    expected_optimizer = ({"dmc_radam": UPDATES, "total": UPDATES} if name.startswith("dmc_") else
                          {"actor_policy_adam": UPDATES, "critic_adam": UPDATES,
                           "actor_belief_adam": 0, "total": 2*UPDATES})
    _require(tr["environment_decisions"] == TARGET and tr["learner_updates"] == UPDATES
             and tr["sampled_replay_rows_with_reuse"] == UPDATES*BATCH and _int(tr["started_deals"], 1)
             and tr["optimizer_steps"] == expected_optimizer, "incomplete training budget for " + name)
    if name in ("h", "p0"):
        _require(data.get("no_hidden_rank_labels_on_sampled_rows") == UPDATES*BATCH,
                 "missing no-privileged-label witness for " + name)
    else:
        b_updates = tr.get("dmc_updates_with_both_b_head_gradients")
        _require(_int(b_updates) and (b_updates == 0 if name == "dmc_a" else 1 <= b_updates <= UPDATES),
                 "missing or inconsistent DMC treatment witness")
    resource = data["resources"]
    fields = ("training_seconds", "training_environment_decisions_per_second", "validation_seconds",
              "process_lifetime_peak_rss_bytes")
    _keys(resource, fields, "resources for " + name)
    _require(all(_number(resource[key], strict=True) for key in fields), "invalid resource counters for " + name)
    ckpt = data["checkpoint"]
    _keys(ckpt, ("sha256", "development_bundle_retained", "matching_scores_for_farmer_seats"),
          "checkpoint for " + name)
    _require(_hash(ckpt["sha256"]) and ckpt["development_bundle_retained"] is False
             and ckpt["matching_scores_for_farmer_seats"] == ["landlord_down", "landlord_up"],
             "invalid checkpoint/reload evidence for " + name)
    models = data["initial_model"]
    module_names = ("general_model",) if name.startswith("dmc_") else ("actor", "critic", "target_actor", "target_critic")
    _keys(models, module_names, "initial parameter evidence for " + name)
    for module in module_names:
        entry = models[module]
        _keys(entry, ("total", "requires_grad", "parameters_sha256"), "initial parameter block")
        _require(_int(entry["total"], 1) and _int(entry["requires_grad"])
                 and entry["requires_grad"] <= entry["total"] and _hash(entry["parameters_sha256"]),
                 "invalid parameter evidence for " + name)
    return _win_vector(data["validation"], name)


def _source_manifest(manifest):
    required = {"refine-logs/icml2027/g2/" + path for path in (
        "bounded_online_pilot.py", "common32_pilot.py", "common_maddpg_v2.py",
        "public_belief_maddpg.py", "public_belief_actor.py")}
    required |= {"refine-logs/icml2027/g1/" + path for path in (
        "audit.py", "common_view.py", "common_replay.py", "common_dmc.py", "common_actors.py",
        "common_e2e.py", "common_maddpg.py")}
    required.add("refine-logs/icml2027/belief/belief_actor.py")
    required |= {"doudizhu/DMC/" + path for path in ("dmc/models.py", "env/env.py", "env/game.py")}
    required |= {"rebuttal_experiments/doudizhu/rebuttal_maddpg/" + path for path in (
        "agent.py", "encoding.py", "environment.py", "networks.py", "replay.py")}
    _keys(manifest, required, "complete runner source manifest")
    _require(all(_hash(value) for value in manifest.values()), "invalid runner source fingerprints")
    return manifest


def _validate_receipt(src, group, plan, commit):
    _keys(src, ("schema", "status", "script_exit_code", "generated_dev_only", "formal_training_or_release",
                "device", "seed_group", "seed_plan", "target_environment_decisions", "git_commit", "provider",
                "source_sha256", "validation_deal_key_sha256", "validation_deal_ids", "arms",
                "training_deal_identity_check", "schedule", "runtime", "journal_sha256", "elapsed_seconds"),
          "runner receipt")
    _require(src["schema"] == RUNNER_SCHEMA and src["status"] == "PASS_BOUNDED_DEV_ONLY"
             and _int(src["script_exit_code"]) and src["script_exit_code"] == 0 and src["device"] == "cpu"
             and src["generated_dev_only"] is True and src["formal_training_or_release"] is False,
             "not the expected successful bounded generated-development CPU receipt")
    _require(_int(src["seed_group"]) and src["seed_group"] == group and src["seed_plan"] == plan
             and src["git_commit"] == commit and src["target_environment_decisions"] == TARGET
             and src["provider"] in ("grok", "codex"), "receipt differs from registered source, stage or seeds")
    source = _source_manifest(src["source_sha256"])
    runtime = src["runtime"]
    _keys(runtime, ("schema", "threads", "cuda_visible"), "common32 single-CPU runtime")
    _require(runtime["schema"] == "g1-common32-v1" and runtime["threads"] == 1
             and runtime["cuda_visible"] is False, "wrong observation schema or accelerator in producer")
    schedule = src["schedule"]
    expected = {"warmup": 256, "interval": 64, "batch_size": BATCH, "target_updates": UPDATES,
                "eps": 0.05, "validation_deals": VALIDATION_DEALS, "validation_seed_base": VALIDATION_BASE}
    _keys(schedule, expected, "fixed training/validation schedule")
    _require(all(schedule[k] == value for k, value in expected.items()), "changed fixed schedule")
    _require(_hash(src["journal_sha256"]) and _number(src["elapsed_seconds"], strict=True),
             "missing run trace identity or elapsed time")

    arms = src["arms"]
    _require(type(arms) is dict and set(arms) == ARMS.keys(), "missing or extra experiment arm")
    keys, wins = None, {}
    for name in ARMS:
        arm_keys, wins[name] = _validate_arm(arms[name], name)
        if keys is None:
            keys = arm_keys
        _require(arm_keys == keys, "arm validation columns differ in identity or order")
    _require(src["validation_deal_ids"] == [deal_id for deal_id, _ in keys]
             and src["validation_deal_key_sha256"] == _sha(_canonical(keys)),
             "validation keys do not match runner digest or IDs")

    family_proofs = src["training_deal_identity_check"]
    _keys(family_proofs, FAMILIES, "family dealer-prefix evidence")
    for family in FAMILIES:
        evidence = family_proofs[family]
        _keys(evidence, ("arms", "complete_started_counts", "prefix_match", "common_started_prefix",
                         "common_started_prefix_sha256"), "training dealer-prefix evidence")
        members = [a for a in ARMS if ARMS[a] == family]
        counts = {a: arms[a]["training"]["started_deals"] for a in members}
        prefix_len = min(counts.values())
        prefix_sha = evidence["common_started_prefix_sha256"]
        _require(evidence["arms"] == members and evidence["complete_started_counts"] == counts
                 and evidence["common_started_prefix"] == prefix_len and _hash(prefix_sha)
                 and evidence["prefix_match"] is True,
                 "inconsistent shared training dealer-prefix evidence")
        for arm in members:
            if counts[arm] == prefix_len:
                _require(arms[arm]["training_deal_keys_sha256"] == prefix_sha,
                         "recorded common prefix disagrees with complete shorter arm")

    _require(arms["dmc_a"]["initial_model"] == arms["dmc_ab"]["initial_model"],
             "DMC pair lacks identical initial parameters")
    entry = {
        "seed_group": group, "provider": src["provider"], "elapsed_seconds": src["elapsed_seconds"],
        "journal_sha256": src["journal_sha256"], "training_deal_identity_check": family_proofs, "runtime": runtime,
        "arms": {name: {"resources": record["resources"], "training": record["training"],
                         "validation_win_rate": sum(wins[name])/VALIDATION_DEALS,
                         "checkpoint_sha256": record["checkpoint"]["sha256"]}
                 for name, record in arms.items()},
    }
    return source, keys, wins, entry


def _comparison(wins, deal_keys, *, other, design, pairing_digest=None):
    left, right = wins["dmc_ab"], wins[other]
    n_a, n_b, m = len(left), len(right), len(deal_keys)
    arm_means = lambda rows: [sum(row) / m for row in rows]
    means_a, means_b = arm_means(left), arm_means(right)
    summary = {
        "arm_a": "dmc_ab", "arm_b": other, "training_design": design,
        "n_training_clusters_per_arm": [n_a, n_b], "n_shared_validation_deals": m,
        "descriptive_grand_contrast_pp": 100 * (sum(means_a)/n_a - sum(means_b)/n_b),
        "per_training_cluster_win_rate": {"dmc_ab": means_a, other: means_b},
        "variance_component_estimate": None,
        "status": "insufficient_data" if min(n_a, n_b) < 2 else "exploratory_development_estimate",
    }
    if min(n_a, n_b) >= 2:
        from development_variance import estimate_development_variance

        digests = [digest for _, digest in deal_keys]
        summary["variance_component_estimate"] = estimate_development_variance(
            left, right, deal_hashes_a=[digests]*n_a, deal_hashes_b=[digests]*n_b, split=DEV_SPLIT,
            design=design, paired_training_manifest_sha256=pairing_digest)
    return summary


def build_report(args):
    _require(platform.system() == "Linux", "only on authorized Linux cloud CPU")
    plan_path_set = {args.design.resolve(), args.approval.resolve()}
    receipt_path_set = {path.resolve() for path in args.receipt}
    _require(len(plan_path_set) == 2 and len(receipt_path_set) == len(args.receipt)
             and not (plan_path_set & receipt_path_set), "design, approval and receipt paths must be distinct")
    design = _read_approved(args.design, args.design_sha256, "pre-outcome development design")
    registered = _design_groups(design)
    approval = _read_approved(args.approval, args.approval_sha256, "receipt approval")
    approved = _approved_receipts(approval, args.design_sha256, len(args.receipt), registered)
    wins = {name: [] for name in ARMS}
    summaries = []
    source = deal_keys = None
    training_initializations = {"dmc": set(), "h": set(), "p0": set()}
    for i, (entry, path) in enumerate(zip(approved, args.receipt)):
        receipt = _read_approved(path, entry["sha256"], f"approved development receipt group {i}")
        current_source, keys, group_wins, facts = _validate_receipt(
            receipt, i, registered[i], design["producer_commit"])
        if source is None:
            source, deal_keys = current_source, keys
        _require(source == current_source, "runner source digests differ across seed groups")
        _require(deal_keys == keys, "ordered shared development validation keys differ across groups")
        for identity, arm, module in (("dmc", "dmc_ab", "general_model"), ("h", "h", "actor"),
                                      ("p0", "p0", "actor")):
            digest = receipt["arms"][arm]["initial_model"][module]["parameters_sha256"]
            _require(digest not in training_initializations[identity], "reused initialization across seed groups")
            training_initializations[identity].add(digest)
        for name in ARMS:
            wins[name].append(group_wins[name])
        facts["approved_receipt_sha256"] = entry["sha256"]
        summaries.append(facts)

    n = len(approved)
    return {
        "schema": REPORT_SCHEMA, "status": "insufficient_data" if n < 2 else "exploratory_development_only",
        "formal_training_or_release": False, "split": DEV_SPLIT, "provider_declared": args.cloud_provider,
        "source_commit": design["producer_commit"], "runner_source_manifest_sha256": _sha(_canonical(source)),
        "preoutcome_design_sha256": args.design_sha256, "approval_sha256": args.approval_sha256,
        "shared_validation_deal_key_sha256": _sha(_canonical(deal_keys)),
        "stage": {"current_completed_groups": n, "registered_groups": len(registered),
                  "remaining_group_ids": list(range(n, len(registered))), "target_per_arm": TARGET},
        "groups": summaries,
        "primary_comparisons": {
            "dmc_ab_minus_dmc_a": _comparison(wins, deal_keys, other="dmc_a", design="paired",
                                                pairing_digest=args.design_sha256),
            "dmc_ab_minus_p0": _comparison(wins, deal_keys, other="p0", design="independent"),
        },
        "scope_guidance": (
            "Use only descriptive wins and measured resource envelopes at this stage; obtain at least two "
            "approved distinct training groups to estimate any crossed variance component."
            if n < 2 else "Use crossed point estimates as inputs to conservative sensitivity scenarios only. "
                          "Keep all comparisons exploratory and do not use this stage to choose a confirmatory seed count."
        ),
        "warnings": [
            "All stages remain below eight training clusters. Forty-eight validation deals per run do not create training replicates.",
            "A+B versus A uses registered common RNG/dealer design, matched initialization and budgets; "
            "different realized histories or replay catalogs are expected and not themselves a mismatch.",
            "A+B versus P0 treats H/P0 and DMC training as independent under disjoint registered seed domains. "
            "The same administrative group ID does not pair the training. Validation deals are shared and induce a paired deal contrast.",
            "Disjoint pseudo-random seeds do not prove stochastic independence or actual use of the registered generator; "
            "common environments, platform effects and selection may still induce dependence.",
            "Artifact hashes pin bytes; external approval, split isolation, preregistration timing and checkout provenance are not authenticated by this report.",
            "Only completed approved stages are summarized. Missing/failed jobs are not reconstructed; do not hide or replace them.",
            "RSS may be sampled arm-level or process-lifetime high-water; cgroup memory includes shared processes. "
            "The stated scopes and timings come from the runner, not from this report.",
            "No raw validation outcomes, weights, simulations, power, significance, terminal test or release are generated here.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--cloud-provider", required=True, choices=("grok", "codex"))
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--design-sha256", required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--receipt", type=Path, action="append", required=True, help="repeat in approved seed-group order")
    args = parser.parse_args()
    try:
        report = build_report(args)
    except Exception as exc:
        print(_canonical({"schema": REPORT_SCHEMA, "status": "rejected_inputs",
                          "split": DEV_SPLIT, "formal_training_or_release": False,
                          "error": {"type": type(exc).__name__, "message": str(exc)}}).decode("ascii"))
        return 1
    print(_canonical(report).decode("ascii"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
