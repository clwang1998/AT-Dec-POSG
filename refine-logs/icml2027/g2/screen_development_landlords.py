"""Cloud-only no-training opponent screen; no external decks or checkpoints."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
SEEDS = tuple(range(2_705_600_000, 2_705_600_064))
FARMER_PANELS = ("small-nonpass-v1", "leave-fewer-ranks-v1")
SEATS = ("landlord", "landlord_down", "landlord_up")
sys.dont_write_bytecode = True


def need(flag, why):
    if not flag:
        raise RuntimeError(why)


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode("ascii")).hexdigest()


def farmer_action(panel, info):
    # Independent, deterministic, and legal reference panels. Neither ranks
    # landlord candidates nor sees the nonacting hands. They are not models
    # under test or strong calibrated farmer opponents.
    candidates = sorted({tuple(sorted(cards)) for cards in info.legal_actions})
    hand = Counter(info.player_hand_cards)
    for a in candidates:
        if len(a) == hand.total():
            return a
    nonpass = [a for a in candidates if a]
    if not nonpass:
        return ()
    if panel == FARMER_PANELS[0]:
        return min(nonpass, key=lambda a: (len(a), a))
    return min(nonpass, key=lambda a: (len(hand - Counter(a)), -len(a), a))


def score_deal(native, proxy, choose, view_from_infoset, weak, legacy_weak, panel, policy, seed):
    env = native.Env(None, seed)
    info = env.reset()
    fingerprint = digest([*(sorted(info.all_handcards[s]) for s in SEATS), sorted(info.three_landlord_cards)])
    step = checks = 0
    ledger = sha256()
    while not env.done:
        need(step < 180, "developer episode exceeded fixed action cap")
        info = env.infoset
        seat = info.player_position
        allowed = proxy(info)
        if seat == "landlord":
            action = choose(policy, view_from_infoset(allowed))
            if policy == weak:
                need(action == legacy_weak(allowed), "legacy weak policy disagreed on its trajectory")
                checks += 1
        else:
            action = farmer_action(panel, allowed)
        need(tuple(sorted(action)) == action and list(action) in info.legal_actions, "illegal or noncanonical move")
        done, utility = env.step(list(action))
        applied = env.game.card_play_action_seq
        need(done == env.done and len(applied) == step+1 and applied[-1][0] == seat and
             tuple(applied[-1][1]) == action, "simulator did not apply logged move")
        ledger.update(canonical([step, seat, action]).encode("ascii") + b"\n")
        step += 1
    need(utility in (-1., 1.), "fixed-role payoff convention changed")
    return {"seed": seed, "deal_sha256": fingerprint, "farmer_win": int(utility > 0),
            "farmer_adp": env.farmer_adp_score, "environment_decisions": step,
            "weak_policy_parity_decisions": checks, "actions_sha256": ledger.hexdigest()}


def run(provider):
    need(platform.system() == "Linux", "requires approved Linux cloud CPU")
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # library imports and CPU setup only
    from common_e2e import LegalOnly, scripted_landlord
    from development_landlords import POLICIES, SCHEMA, WEAK, SHEDDING, choose_landlord, view_from_infoset
    need(not native.torch.cuda.is_available() and native.torch.get_num_threads() == 1, "CPU single-thread only")
    need(set(POLICIES) == {WEAK, SHEDDING}, "screen must not add or replace candidates after outcomes")
    start = perf_counter()
    panels, benchmark = {}, None
    for panel in FARMER_PANELS:
        results = {}
        for policy in POLICIES:
            results[policy] = [
                score_deal(native, LegalOnly, choose_landlord, view_from_infoset, WEAK,
                           scripted_landlord, panel, policy, seed) for seed in SEEDS
            ]
            deals = [r["deal_sha256"] for r in results[policy]]
            need(len(set(deals)) == len(SEEDS), "screen generated repeated deck")
            benchmark = deals if benchmark is None else benchmark
            need(benchmark == deals, "unmatched developer decks")
        weak, candidate = results[WEAK], results[SHEDDING]
        nw = sum(r["farmer_win"] for r in weak)
        ns = sum(r["farmer_win"] for r in candidate)
        delta_adp = sum(a["farmer_adp"] - b["farmer_adp"] for a, b in zip(candidate, weak))/len(SEEDS)
        # Select a stronger reproducible candidate only if reference farmers
        # do not both collapse to all wins or all losses on the new policy.
        # At least 4 paired-net farmer losses versus weak (6.25 pp), and ADP
        # not better for farmers, in each panel. No claim of significance.
        qualifies = 4 <= ns <= len(SEEDS)-4 and nw-ns >= 4 and delta_adp <= 0.
        panels[panel] = {"records": results, "farmer_wins": {WEAK: nw, SHEDDING: ns},
                         "farmer_adp_candidate_minus_weak": delta_adp, "qualifies": qualifies}
    return {
        "schema": "g2-opponent-screen-dev-v1", "provider": provider, "device": "cpu",
        "status": "SCREEN_COMPLETE_DEV_ONLY", "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": platform.python_version(), "torch": str(native.torch.__version__),
        "numpy": native.np.__version__, "opponent_schema": SCHEMA, "generated_dev_deals": len(SEEDS),
        "panel_rule": "in BOTH developer panels: net >=4 fewer farmer wins; candidate wins nondegenerate (4..60); farmer ADP no greater",
        "eligible_for_separate_development_protocol": SHEDDING if all(x["qualifies"] for x in panels.values()) else None,
        "panels": panels, "elapsed_seconds": round(perf_counter()-start, 6), "weights_loaded": 0,
        "scope": "No training, no sealed or archived data; reference heuristics only, not team models under test.",
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", required=True, choices=("grok", "codex"))
    parser.add_argument("--generated-dev-only", required=True, action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.cloud_provider), separators=(",", ":"), sort_keys=True, allow_nan=False))
