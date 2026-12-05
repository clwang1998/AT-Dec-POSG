"""Source-only E3 same-state one-slot matched-mask development fixture.

Construct legal prefixes from one fresh conditioned development deck. At the
end of each prefix compare inputs to the same frozen randomly initialized DMC
actor. Never apply an intervention action, compute payoff effects or load a
checkpoint. The landlord slot is a coarse placebo, not uninformative.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import subprocess
import sys


sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G1 = HERE.parent / "g1"
ROOT = HERE.parents[2]
DEVELOPER_SEED = 2_714_891_401
MODEL_SEED = 2_714_891_402
PASS = "PASS_E3_ONE_SLOT_SAME_STATE_FIXTURE_ONLY"
FAIL = "FAIL_E3_ONE_SLOT_SAME_STATE_FIXTURE_ONLY"


def need(ok, why):
    if not bool(ok):
        raise ValueError(why)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _hash(value):
    return sha256(canonical(value)).hexdigest()


def _choose_slots(view):
    """Nearest teammate only; one landlord same-block comparator; never rematch."""
    need(all(e is None or e.cards is not None for e in view.trace), "must enter with intact observed events")
    teammate = cv.SEATS[2] if view.seat == cv.SEATS[1] else cv.SEATS[1]
    target = next((i for i in range(cv.WINDOW-1, -1, -1)
                   if view.trace[i] is not None and view.trace[i].seat == teammate), None)
    if target is None:
        return "no_teammate_event", None, None
    lag = cv.WINDOW-target
    block = (lag-1)//3
    controls = [i for i, e in enumerate(view.trace) if e is not None and e.seat == cv.SEATS[0]
                and (cv.WINDOW-i-1)//3 == block]
    need(len(controls) == 1, "unique same-age-block occupied landlord comparator missing")
    control = controls[0]
    need(abs(control-target) == 1, "same-block chronological lag is not adjacent for these roles")
    teammate_cards, landlord_cards = view.trace[target].cards, view.trace[control].cards
    if bool(teammate_cards) != bool(landlord_cards):
        return "pass_play_status_mismatch", target, control
    if len(teammate_cards) != len(landlord_cards):
        return "nonpass_card_count_mismatch", target, control
    return "matched_play" if teammate_cards else "matched_pass", target, control


def _bytes_equal(a, b):
    return a.shape == b.shape and a.dtype.str == b.dtype.str and a.tobytes() == b.tobytes()


def _pack_slot_erasure(clean, slot):
    need(type(slot) is int and 0 <= slot < cv.WINDOW and clean.view.trace[slot] is not None,
         "mask must target one real history slot")
    entries = clean.view.trace
    entry = entries[slot]
    need(entry.cards is not None and entry.seat != clean.view.seat, "already erased or own event")
    changed = entries[:slot] + (cv.Event(entry.seat, None),) + entries[slot+1:]
    view = replace(clean.view, trace=changed)
    encoded = cv.pack(view)
    pack = cv.Packed(*(bridge._frozen(x) for x in (encoded.h, encoded.candidates, encoded.dmc_z, encoded.dmc_x)))
    masked = bridge.verify_decision(bridge.Decision(view, pack, clean.schema, bridge._decision_digest(view, pack)))
    orig = clean.packed
    need(all(getattr(clean.view, k) == getattr(masked.view, k) for k in (
        "seat", "own", "bottom", "played", "unseen", "remaining", "candidates")), "legal snapshot changed")
    need([i for i, (a, b) in enumerate(zip(entries, masked.view.trace)) if a != b] == [slot]
         and clean.digest != masked.digest, "erasure did not change exactly the selected event")
    need(_bytes_equal(orig.h[:cv.H_SNAPSHOT], pack.h[:cv.H_SNAPSHOT])
         and _bytes_equal(orig.candidates, pack.candidates) and _bytes_equal(orig.dmc_x, pack.dmc_x)
         and _bytes_equal(orig.dmc_z[:, :8], pack.dmc_z[:, :8]), "snapshot or catalog tensor bytes changed")

    h0 = orig.h[cv.H_SNAPSHOT:].reshape(cv.WINDOW, 58)
    h1 = pack.h[cv.H_SNAPSHOT:].reshape(cv.WINDOW, 58)
    pad = sum(x is None for x in entries)
    z_slot = cv.WINDOW-1-(slot-pad)
    need(_bytes_equal(h0[:, :3], h1[:, :3]) and h0[slot, 3] == 0 and h1[slot, 3] == 1
         and not h1[slot, 4:].any() and np.all(pack.dmc_z[:, 8+z_slot] == -2),
         "mask marker, sender or payload mismatch")
    need([i for i, (a, b) in enumerate(zip(h0, h1)) if not _bytes_equal(a, b)] == [slot]
         and [i for i in range(cv.WINDOW) if not _bytes_equal(orig.dmc_z[:, 8+i], pack.dmc_z[:, 8+i])] == [z_slot],
         "mask altered untargeted hidden slots")
    if not entry.cards:
        need(h0[slot, :3].sum() == 1 and not h0[slot, 3:].any()
             and np.all(orig.dmc_z[:, 8+z_slot] == 0), "true pass cannot be padding or erased")
    if pad:
        need(not h1[:pad].any() and np.all(pack.dmc_z[:, 8:8+pad] == -1), "padding became a real record")
    return masked


def _generated_deck():
    # Env.reset explicit order: landlord(20), landlord_up(17), landlord_down(17).
    # Reserve cards needed by all public legal fixture prefixes, then use a
    # fixed independent development PRNG to fill the other ranks exactly once.
    landlord, up, down = [3, 3, 6, 6, 6, 6], [5, 5], [4, 4, 4, 4]
    pool = [r for r, n in cv.DECK.items() for _ in range(n)]
    for rank in landlord+up+down:
        pool.remove(rank)
    np.random.default_rng(DEVELOPER_SEED).shuffle(pool)
    deck = [*landlord, *pool[:14], *up, *pool[14:29], *down, *pool[29:]]
    need(len(deck) == 54 and Counter(deck) == cv.DECK, "fixture constructed a noncanonical deck")
    return deck


def _scenes():
    p = ()
    return (
        ("down_no_teammate", "landlord_down", ((3,),), "no_teammate_event"),
        ("down_matched_pass", "landlord_down", ((3,), (4,), p, p), "matched_pass"),
        ("down_matched_play", "landlord_down", ((3,), (4,), (5,), (6,)), "matched_play"),
        ("down_status_mismatch", "landlord_down", ((3,), (4,), p, (6,)), "pass_play_status_mismatch"),
        ("down_count_mismatch", "landlord_down", ((3, 3), (4, 4), (5, 5), (6, 6, 6, 6)),
         "nonpass_card_count_mismatch"),
        ("up_matched_pass", "landlord_up", ((3,), (4,), (5,), p, p), "matched_pass"),
        ("up_matched_play", "landlord_up", ((3,), (4,)), "matched_play"),
        ("up_status_mismatch", "landlord_up", ((3,), p), "pass_play_status_mismatch"),
        # A play/one-card comparator exists in the older block. The most
        # recent teammate passed against a bomb, so it must not be replaced.
        ("up_status_mismatch_no_rematch", "landlord_up", ((3,), (4,), (5,), (6, 6, 6, 6), p),
         "pass_play_status_mismatch"),
        ("up_count_mismatch", "landlord_up", ((3, 3), (4, 4, 4, 4)), "nonpass_card_count_mismatch"),
    )


def _prefix(deck, moves, receiver):
    env = native.Env(None, DEVELOPER_SEED)
    env.reset(deck_cards=deck)
    for i, cards in enumerate(moves):
        seat = cv.TURN[i % 3]
        need(env.acting_position == seat and list(cards) in env.infoset.legal_actions,
             f"precommitted conditioned development move not legal at {i}")
        done, reward = env.step(list(cards))
        ledger = env.game.card_play_action_seq
        need(not done and reward == 0 and len(ledger) == i+1 and ledger[-1][0] == seat
             and tuple(ledger[-1][1]) == cards, "development prefix was not applied")
    need(env.acting_position == receiver and not env.done, "prefix receiver is not live")
    return env


def _forward(model, frame):
    v = model.score(frame)
    need(v.shape == (len(frame.view.candidates),) and np.isfinite(v).all(), "invalid scores")
    index = int(v.argmax())
    return v, index


def _model_digest(model):
    h = sha256()
    for name, tensor in model.model.state_dict().items():
        value = tensor.detach().numpy()
        h.update(canonical([name, value.shape, value.dtype.str])+b"\0"+value.tobytes())
    return h.hexdigest()


def _fixed_snapshot_digest(frame):
    p = frame.packed
    h = sha256()
    for x in (p.h[:cv.H_SNAPSHOT], p.candidates, p.dmc_z[:, :8], p.dmc_x):
        h.update(canonical([x.shape, x.dtype.str])+b"\0"+x.tobytes())
    return h.hexdigest()


def _describe_slot(view, slot):
    if slot is None:
        return None
    e = view.trace[slot]
    return {"sender": e.seat, "lag": cv.WINDOW-slot, "age_block": (cv.WINDOW-slot-1)//3,
            "is_pass": not e.cards, "card_count": len(e.cards)}


def _analyze_scene(model, env, scene, moves, expected):
    info = env.infoset
    ledger = tuple((seat, tuple(action)) for seat, action in env.game.card_play_action_seq)
    clean = bridge.verify_decision(bridge.capture_decision(LegalOnly(info)))
    zero = bridge.capture_decision(LegalOnly(info), fraction=0, deal_seed=DEVELOPER_SEED, next_step=len(moves))
    need(zero.view == clean.view and zero.digest == clean.digest, "zero erase changed typed view/digest")
    for key in ("h", "candidates", "dmc_z", "dmc_x"):
        need(_bytes_equal(getattr(zero.packed, key), getattr(clean.packed, key)), "zero changed " + key)
    oracle_candidates = tuple(sorted({tuple(sorted(action)) for action in info.legal_actions}))
    need(clean.view.candidates == oracle_candidates, "actor catalog differs from referee options")
    original, action_index = _forward(model, clean)
    zero_score, zero_choice = _forward(model, zero)
    need(_bytes_equal(original, zero_score) and action_index == zero_choice, "zero changed scores/actions")
    status, target, control = _choose_slots(clean.view)
    need(status == expected, f"{scene}: expected {expected}, got {status}")
    out = {"scene": scene, "receiver": clean.view.seat, "history_slots": sum(e is not None for e in clean.view.trace),
           "candidate_count": len(oracle_candidates), "status": status, "target": _describe_slot(clean.view, target),
           "comparison_landlord": _describe_slot(clean.view, control), "snapshot_and_legal_catalog_sha256":
           _fixed_snapshot_digest(clean), "intact_decision_sha256": clean.digest, "p0_decision_sha256": zero.digest,
           "score_contrast": None}
    for frame, picked in ((clean, action_index), (zero, zero_choice)):
        need(list(bridge.action_for(frame, picked)) in info.legal_actions, "clean policy choice is not legal")
    if status.startswith("matched_"):
        masked = {"teammate": _pack_slot_erasure(clean, target), "landlord_placebo": _pack_slot_erasure(clean, control)}
        out["masked_decision_sha256"] = {name: packet.digest for name, packet in masked.items()}
        need(len(set(out["masked_decision_sha256"].values())) == 2, "target and comparison unexpectedly use same mask")
        sc = {name: _forward(model, f) for name, f in masked.items()}
        for name, (_, ix) in sc.items():
            need(_fixed_snapshot_digest(masked[name]) == out["snapshot_and_legal_catalog_sha256"]
                 and list(bridge.action_for(masked[name], ix)) in info.legal_actions, "masked actor option is not legal")
        target_v, target_i = sc["teammate"]
        place_v, place_i = sc["landlord_placebo"]
        out["score_contrast"] = {
            "max_abs_teammate_minus_intact": float(np.max(np.abs(target_v-original))),
            "max_abs_landlord_placebo_minus_intact": float(np.max(np.abs(place_v-original))),
            "max_abs_teammate_minus_placebo": float(np.max(np.abs(target_v-place_v))),
            "greedy_candidate_indices": [action_index, target_i, place_i],
        }
    need(env.infoset is info and env.acting_position == clean.view.seat and not env.done
         and tuple((seat, tuple(action)) for seat, action in env.game.card_play_action_seq) == ledger,
         "same-state scoring unexpectedly advanced or changed simulator source")
    return out


def run(receipt):
    global native, np, cv, bridge, LegalOnly
    sources = (Path(__file__).resolve(), G1/"audit.py", G1/"common_view.py", G1/"common_replay.py",
               G1/"common_dmc.py", G1/"common_e2e.py", ROOT/"doudizhu/DMC/dmc/models.py",
               ROOT/"doudizhu/DMC/env/game.py", ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/environment.py")
    receipt["source_sha256"] = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in sources}
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # safe leaf/setup import, never run old audit
    import common_view as cv
    import common_replay as bridge
    from common_dmc import DmcAgent
    from common_e2e import LegalOnly

    np, torch = native.np, native.torch
    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "requires single-thread CPU")
    torch.use_deterministic_algorithms(True)
    model = DmcAgent("dmc_ab", seed=MODEL_SEED)
    before = _model_digest(model)
    deck = _generated_deck()
    records = []
    counts = {s: Counter() for s in cv.SEATS[1:]}
    for scene, seat, prefix, expected in _scenes():
        env = _prefix(deck, prefix, seat)
        row = _analyze_scene(model, env, scene, prefix, expected)
        records.append(row)
        counts[seat][row["status"]] += 1
        counts[seat]["all_constructed_decisions"] += 1
    need(all(counts[s]["matched_play"] == counts[s]["matched_pass"] == 1
             and counts[s]["nonpass_card_count_mismatch"] == 1 for s in cv.SEATS[1:])
         and counts["landlord_down"]["pass_play_status_mismatch"] == 1
         and counts["landlord_up"]["pass_play_status_mismatch"] == 2
         and counts["landlord_down"]["no_teammate_event"] == 1,
         "fixture did not exercise the required legal statuses")
    need(len(records) == 10 and sum(r["score_contrast"] is not None for r in records) == 4,
         "unmatched rows must contribute denominator only")
    need(model.updates == 0 and _model_digest(model) == before, "frozen random stage changed weights/buffers")
    receipt.update(runtime={"numpy": np.__version__, "torch": str(torch.__version__), "threads": 1},
                   actor_schema=cv.SCHEMA, randomized_untrained_model_sha256=before,
                   constructed_deal_sha256=_hash(deck), unchanged_model_and_buffers=True,
                   same_state_records=records, constructed_decisions_by_seat={s: dict(c) for s, c in counts.items()},
                   legal_prefix_moves_applied=sum(len(prefix) for _, _, prefix, _ in _scenes()),
                   first_receiver_scope="no target is possible only for first farmer to act (down); up already sees down turn",
                   manipulated_actions_executed=0, full_rollouts=0, payoff_comparisons=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", required=True, choices=("grok", "codex"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--generated-dev-only", required=True, action="store_true")
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        parser.error("--expected-commit requires full lowercase SHA-1")
    receipt = {"schema": "e3-one-slot-same-state-development-fixture-v1", "status": FAIL,
               "provider_declared": args.cloud_provider, "expected_commit": args.expected_commit,
               "git_commit": None, "generated_dev_only": True, "device": "cpu", "optimizer_updates": 0,
               "weight_files_read": 0, "data_files_read": 0, "formal_training_or_release": False,
               "scope": "same-state design plumbing only; not win rate, signaling evidence or an informative placebo null"}
    try:
        need(platform.system() == "Linux", "run only on authorized Linux cloud CPU")
        receipt["git_commit"] = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                                                capture_output=True, check=True, text=True, timeout=8).stdout.strip()
        need(receipt["git_commit"] == args.expected_commit, "source commit mismatch")
        run(receipt)
        receipt["status"] = PASS
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    print(canonical(receipt).decode("ascii"))
    return 0 if receipt["status"] == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
