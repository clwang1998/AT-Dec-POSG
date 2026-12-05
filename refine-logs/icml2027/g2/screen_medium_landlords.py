"""Source-only medium opponent fallback, with independent staged confirmation.

Do not run until explicitly approved after the stronger-design support gate.
Both phases use new generated development deals and fixed scripted farmers;
neither imports a trained policy, runs an old audit, or authorizes training.
Confirm only the chosen candidate, alongside the two frozen references.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import monotonic

sys.dont_write_bytecode = True
from development_landlords import (SCHEMA as LANDLORD_SCHEMA, SHEDDING, WEAK, LandlordView,
                                   _validate as validate_landlord_view, choose_landlord, view_from_infoset)
from screen_development_landlords import FARMER_PANELS, SEATS, farmer_action

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
SCHEMA = "g2-medium-landlord-fallback-dev-v1"
N_DEALS = 96
SELECT_BASE, CONFIRM_BASE = 2_714_630_000, 2_714_640_000
DOMAINS = {"select": (SELECT_BASE, SELECT_BASE + N_DEALS - 1),
           "confirm": (CONFIRM_BASE, CONFIRM_BASE + N_DEALS - 1)}
CANDIDATES = {"medium-threat-2-v1": 2, "medium-threat-4-v1": 4}
REFERENCES = (WEAK, SHEDDING)
MIN_NET = 8
BOUNDED_SECONDS = 1500


def need(ok, why):
    if not bool(ok):
        raise ValueError(why)


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(value):
    return sha256(canon(value)).hexdigest()


def is_sha(value, length=64):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def choose_medium(policy: str, view: LandlordView) -> tuple[int, ...]:
    """Versioned deterministic wrapper of the unchanged public legal chooser."""
    need(type(policy) is str and policy in (*REFERENCES, *CANDIDATES), "unregistered landlord policy")
    if policy in REFERENCES:
        return choose_landlord(policy, view)
    validate_landlord_view(view)
    if view.own in view.candidates:
        return view.own  # A referee-listed immediate out on a response or lead.
    if () not in view.candidates or min(view.remaining[1:]) <= CANDIDATES[policy]:
        return choose_landlord(SHEDDING, view)
    return ()


def _play(native, legal_proxy, legacy_weak, panel, policy, seed, deadline):
    env = native.Env(None, seed)
    initial = env.reset()
    # Only the referee creates this partition fingerprint; no player sees it.
    fingerprint = digest([*(sorted(initial.all_handcards[s]) for s in SEATS),
                          sorted(initial.three_landlord_cards)])
    step = 0
    ledger = sha256()
    branches = {"legal_out": 0, "free_lead": 0, "threat_response": 0, "pass_response": 0}
    while not env.done:
        need(step < 180 and monotonic() < deadline, "developer episode exceeded step or wall cap")
        info = env.infoset
        seat = info.player_position
        legal = legal_proxy(info)
        if seat == "landlord":
            view = view_from_infoset(legal)
            action = choose_medium(policy, view)
            need(action in view.candidates, "landlord action is absent from typed referee catalog")
            if policy == WEAK:
                need(action == legacy_weak(legal), "frozen weak reference no longer matches established chooser")
            if policy in CANDIDATES:
                if view.own in view.candidates:
                    need(action == view.own, "medium failed to take immediate legal out")
                    branches["legal_out"] += 1
                elif () not in view.candidates:
                    need(action == choose_landlord(SHEDDING, view), "medium lead differs from shedding")
                    branches["free_lead"] += 1
                elif min(view.remaining[1:]) <= CANDIDATES[policy]:
                    need(action == choose_landlord(SHEDDING, view), "medium threatened response differs from shedding")
                    branches["threat_response"] += 1
                else:
                    need(action == (), "medium is not passing on unthreatened response")
                    branches["pass_response"] += 1
        else:
            need(seat in SEATS[1:], "unexpected acting farmer role")
            action = farmer_action(panel, legal)
        need(env.acting_position == seat and tuple(sorted(action)) == action and list(action) in info.legal_actions,
             "noncanonical or nonreferee action")
        done, utility = env.step(list(action))
        applied = env.game.card_play_action_seq
        need(done == env.done and len(applied) == step+1 and applied[-1][0] == seat
             and tuple(applied[-1][1]) == action, "simulator did not apply the logged action")
        ledger.update(canon([step, seat, action])+b"\n")
        step += 1
    need(utility in (-1., 1.), "fixed-role terminal payoff convention changed")
    return {"seed": seed, "deal_sha256": fingerprint, "farmer_win": int(utility > 0),
            "farmer_adp": env.farmer_adp_score, "environment_decisions": step,
            "landlord_branch_counts": branches, "action_sha256": ledger.hexdigest()}


def _signed_paired_difference(left, right):
    same, up, down = 0, 0, 0
    need(len(left) == len(right) == N_DEALS, "need complete paired panels")
    for aw, bw in zip(left, right):
        if aw == bw:
            same += 1
        elif aw > bw:
            up += 1
        else:
            down += 1
    return {"left_won_right_lost": up, "left_lost_right_won": down,
            "same_outcome": same, "net_left_minus_right": up-down}


def _summarize(records, candidates, phase):
    """Recalculate eligibility and winner from exact ordered binary outcomes."""
    need(type(records) is dict and set(records) == set(FARMER_PANELS), "wrong or missing farmer panels")
    expected_seeds = list(range(DOMAINS[phase][0], DOMAINS[phase][1]+1))
    policies = (*REFERENCES, *candidates)
    keys, summaries = None, {}
    for panel in FARMER_PANELS:
        entries = records[panel]
        need(type(entries) is dict and set(entries) == set(policies), "wrong candidate set for stage")
        outcomes = {}
        for name in policies:
            rows = entries[name]
            need(type(rows) is list and len(rows) == N_DEALS, "incomplete staged dealer outcomes")
            need(all(type(row) is dict and type(row.get("seed")) is int and is_sha(row.get("deal_sha256"))
                     and type(row.get("farmer_win")) is int and row["farmer_win"] in (0, 1) for row in rows),
                 "invalid dealt outcome receipt")
            deal_keys = [(row["seed"], row["deal_sha256"]) for row in rows]
            need([seed for seed, _ in deal_keys] == expected_seeds
                 and len({sha for _, sha in deal_keys}) == N_DEALS, "nonunique or reordered development deals")
            keys = deal_keys if keys is None else keys
            need(keys == deal_keys, "paired panels do not share ordered initial deals")
            outcomes[name] = [row["farmer_win"] for row in rows]
        wins = {name: sum(values) for name, values in outcomes.items()}
        summary = {"farmer_wins": wins, "candidates": {}}
        for name in candidates:
            count = wins[name]
            weak = _signed_paired_difference(outcomes[WEAK], outcomes[name])
            strong = _signed_paired_difference(outcomes[name], outcomes[SHEDDING])
            # Integers avoid rounding the 15% and 85% boundaries.
            support = 15*N_DEALS <= 100*count <= 85*N_DEALS
            summary["candidates"][name] = {
                "farmer_win_rate": count/N_DEALS, "in_15_to_85_percent_support": support,
                "paired_weak_minus_candidate": weak, "paired_candidate_minus_strong": strong,
                "qualifies": support and weak["net_left_minus_right"] >= MIN_NET
                and strong["net_left_minus_right"] >= MIN_NET,
            }
        summaries[panel] = summary
    eligible = [name for name in candidates if all(summaries[p]["candidates"][name]["qualifies"]
                                                    for p in FARMER_PANELS)]
    worst_distance = {name: max(abs(summaries[p]["farmer_wins"][name]-N_DEALS//2) for p in FARMER_PANELS)
                      for name in candidates}
    selected = min(eligible, key=lambda name: (worst_distance[name], name)) if eligible else None
    return {"panels": summaries, "qualifying_candidates": eligible, "worst_panel_distance_in_wins": worst_distance,
            "recomputed_candidate": selected, "ordered_deal_key_sha256": digest(keys)}, keys


def _selection_from_receipt(path, expected_digest, commit, source_digests):
    need(path.is_file() and is_sha(expected_digest), "confirmation requires exact approved selection receipt")
    with path.open("rb") as handle:
        raw = handle.read(1024*1024 + 1)
    need(len(raw) <= 1024*1024 and sha256(raw).hexdigest() == expected_digest,
         "wrong approved selection receipt bytes")
    result = json.loads(raw.decode("utf-8"))
    need(type(result) is dict and result.get("schema") == SCHEMA and result.get("stage") == "select"
         and result.get("status") == "SELECTED_DEV_CANDIDATE_ONLY" and result.get("generated_dev_only") is True
         and result.get("formal_training_or_release") is False and result.get("script_exit_code") == 0
         and result.get("git_commit") == commit and result.get("source_sha256") == source_digests,
         "selection receipt is failed, out of scope, or from different source")
    summary, keys = _summarize(result.get("records"), tuple(CANDIDATES), "select")
    selected = result.get("selected_candidate")
    need(selected in CANDIDATES and summary["recomputed_candidate"] == selected
         and summary == result.get("summary"), "selection receipt does not reproduce the frozen rule")
    return selected, {digest_ for _, digest_ in keys}


def run(args, receipt, deadline):
    need(platform.system() == "Linux", "requires approved Linux cloud CPU")
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True, timeout=8).stdout.strip()
    receipt["git_commit"] = head
    need(head == args.expected_commit, "source commit differs from expected")
    sources = (Path(__file__).resolve(), HERE/"development_landlords.py", HERE/"screen_development_landlords.py",
               G1/"audit.py", G1/"common_e2e.py", ROOT/"doudizhu/DMC/env/game.py",
               ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/environment.py")
    source_digests = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in sources}
    receipt["source_sha256"] = source_digests
    need(source_digests["refine-logs/icml2027/g2/development_landlords.py"] == args.expected_shedding_source_sha256
         and source_digests["refine-logs/icml2027/g2/screen_development_landlords.py"] == args.expected_farmer_source_sha256,
         "frozen shedding or farmer-panel source hash differs")
    selected, prior_fingerprints = None, set()
    if args.stage == "confirm":
        selected, prior_fingerprints = _selection_from_receipt(
            args.approved_selection, args.approved_selection_sha256, head, source_digests)
        receipt["approved_selection_sha256"] = args.approved_selection_sha256
    candidates = tuple(CANDIDATES) if args.stage == "select" else (selected,)
    receipt["candidate_set_actually_evaluated"] = list(candidates)
    receipt["selected_candidate"] = selected

    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # library setup only, no original screen or audit main runs
    from common_e2e import LegalOnly, scripted_landlord

    need(not native.torch.cuda.is_available() and native.torch.get_num_threads() == 1,
         "requires single-thread CPU runtime")
    receipt["runtime"] = {"numpy": native.np.__version__, "torch": str(native.torch.__version__), "threads": 1}
    records = receipt["records"] = {}
    for panel in FARMER_PANELS:
        panel_records = records[panel] = {}
        for name in (*REFERENCES, *candidates):
            rows = panel_records[name] = []
            for seed in range(DOMAINS[args.stage][0], DOMAINS[args.stage][1]+1):
                row = _play(native, LegalOnly, scripted_landlord, panel, name, seed, deadline)
                need(row["deal_sha256"] not in prior_fingerprints, "confirmation overlaps selection initial deals")
                rows.append(row)
    summary, _ = _summarize(records, candidates, args.stage)
    receipt["summary"] = summary
    if args.stage == "select":
        selected = summary["recomputed_candidate"]
        receipt["selected_candidate"] = selected
        receipt["status"] = "SELECTED_DEV_CANDIDATE_ONLY" if selected else "NO_ELIGIBLE_DEV_CANDIDATE"
    else:
        receipt["confirmed_candidate"] = selected if summary["recomputed_candidate"] == selected else None
        receipt["status"] = "CONFIRMED_DEV_CANDIDATE_ONLY" if receipt["confirmed_candidate"] else "FAILED_DEV_CONFIRMATION"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", required=True, choices=("grok", "codex"))
    parser.add_argument("--generated-dev-only", required=True, action="store_true")
    parser.add_argument("--stage", required=True, choices=("select", "confirm"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-shedding-source-sha256", required=True)
    parser.add_argument("--expected-farmer-source-sha256", required=True)
    parser.add_argument("--approved-selection", type=Path)
    parser.add_argument("--approved-selection-sha256")
    args = parser.parse_args()
    if not is_sha(args.expected_commit, 40) or not is_sha(args.expected_shedding_source_sha256) or not is_sha(
            args.expected_farmer_source_sha256):
        parser.error("must supply exact lowercase commit and source digests")
    if args.stage == "select" and (args.approved_selection is not None or args.approved_selection_sha256 is not None):
        parser.error("selection may not read a receipt")
    if args.stage == "confirm" and (args.approved_selection is None or not is_sha(args.approved_selection_sha256)):
        parser.error("confirmation must be pinned to a single approved selection receipt")
    started = monotonic()
    receipt = {"schema": SCHEMA, "status": "DEV_SCREEN_EXECUTION_ERROR", "stage": args.stage,
               "provider_declared": args.cloud_provider, "device": "cpu", "generated_dev_only": True,
               "formal_training_or_release": False, "weights_loaded": 0, "optimizer_updates": 0,
               "platform": platform.system(), "python": platform.python_version(), "landlord_view_schema": LANDLORD_SCHEMA,
               "candidate_thresholds_min_farmer_hand": CANDIDATES, "source_domains": DOMAINS,
               "deals_per_panel_per_phase": N_DEALS, "reference_policies": REFERENCES, "farmer_panels": FARMER_PANELS,
               "eligibility_rule": "both panels: 15..85 percent farmer WP, paired net weak−candidate >=8 and candidate−strong >=8",
               "selection_tie_break": "smallest worst-panel absolute count distance to 48/96 then ascending fixed identifier",
               "scope": "scripted opponent calibration only; no learned comparisons, no gate or training release"}
    try:
        run(args, receipt, started+BOUNDED_SECONDS)
        receipt["script_exit_code"] = 0
    except Exception as error:
        receipt["script_exit_code"] = 1
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
    receipt["elapsed_seconds"] = round(monotonic()-started, 6)
    print(canon(receipt).decode("ascii"))
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
