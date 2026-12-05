"""E3 cloud CPU input/rollout fixture with fresh deals and random DMC weights.

Nothing trains, loads a checkpoint, calls old audit entry points, or makes a
performance claim. A future empirical E3 run must instead receive frozen,
hash-identified fresh development checkpoints inside an authorized cloud job.
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import platform
import re
import subprocess
import sys
from time import monotonic


sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
DEV_SEEDS = (2_711_400_000, 2_711_400_001, 2_711_400_002)
INIT_SEED = 2_711_400_173
MASK_SEED = 2_711_400_211
ARMS = ("dmc_a", "dmc_ab")
PASS = "PASS_E3_GENERATED_DEV_MASK_FIXTURE_ONLY"
FAIL = "FAIL_E3_GENERATED_DEV_MASK_FIXTURE_ONLY"


def need(ok, why):
    if not bool(ok):
        raise ValueError(why)


def canon(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def digest(value):
    return sha256(canon(value)).hexdigest()


def _file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _view_opponent(info):
    # LegalOnly admits exactly this typed projector's declared fields; the
    # policy below never receives the raw simulation infoset.
    packet = landlord.view_from_infoset(LegalOnly(info))
    return packet, landlord.choose_landlord(landlord.SHEDDING, packet)


def _bytes_eq(left, right, reason):
    need(left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes(), reason)


def _array_pack_eq(a, b, reason):
    for key in ("h", "candidates", "dmc_z", "dmc_x"):
        _bytes_eq(getattr(a, key), getattr(b, key), reason + " " + key)


def _validate_mask(clean, masked, stats):
    view, erased = clean.view, masked.view
    teammate = cv.SEATS[2] if view.seat == cv.SEATS[1] else cv.SEATS[1]
    for key in ("seat", "own", "bottom", "played", "candidates", "remaining", "unseen"):
        need(getattr(view, key) == getattr(erased, key), "p=1 changed mandatory field " + key)
    p, q = clean.packed, masked.packed
    _bytes_eq(p.h[:cv.H_SNAPSHOT], q.h[:cv.H_SNAPSHOT], "masked H snapshot changed")
    _bytes_eq(p.candidates, q.candidates, "masked candidates changed")
    _bytes_eq(p.dmc_z[:, :8], q.dmc_z[:, :8], "masked DMC snapshot or candidates changed")
    _bytes_eq(p.dmc_x, q.dmc_x, "masked DMC seat changed")
    h0 = p.h[cv.H_SNAPSHOT:].reshape(cv.WINDOW, 58)
    h1 = q.h[cv.H_SNAPSHOT:].reshape(cv.WINDOW, 58)
    # DMC is left padded, then newest through oldest; H is chronological.
    padding = sum(evt is None for evt in view.trace)
    touched = 0
    for i, (before, after) in enumerate(zip(view.trace, erased.trace)):
        targeted = before is not None and before.seat == teammate
        dmc_index = i if i < padding else cv.WINDOW - 1 - (i - padding)
        z0, z1 = p.dmc_z[:, 8+dmc_index], q.dmc_z[:, 8+dmc_index]
        if targeted:
            need(before.cards is not None and after == cv.Event(teammate, None), "wrong teammate target slot")
            _bytes_eq(h0[i, :3], h1[i, :3], "mask changed H sender")
            need(h0[i, 3] == 0 and h1[i, 3] == 1 and not h1[i, 4:].any()
                 and np.all(z1 == -2), "mask marker not represented independently of pass or padding")
            if before.cards == ():
                need(not h0[i, 4:].any() and np.all(z0 == 0), "real pass encoding differs from zero payload")
                stats["masked_true_pass_views"] += 1
            else:
                need(h0[i, 4:].any() and np.any(z0 == 1), "missing real nonpass card payload")
                stats["masked_nonpass_views"] += 1
            touched += 1
        else:
            need(before == after, "untargeted event payload changed")
            _bytes_eq(h0[i], h1[i], "untargeted H event changed")
            _bytes_eq(z0, z1, "untargeted DMC event changed")
            if before is None:
                need(not h0[i].any() and np.all(z0 == -1), "real padding marker changed")
                stats["untouched_padding_views"] += 1
            elif before.cards == ():
                need(h0[i, :3].sum() == 1 and not h0[i, 3:].any() and np.all(z0 == 0),
                     "untargeted pass marker changed")
                stats["untouched_actual_pass_views"] += 1
            else:
                stats["untouched_real_event_views"] += 1
    need((clean.digest != masked.digest) == (touched > 0), "mask did not match digest equality")
    return touched


def _repack(frame):
    # Preserve the original digest; an independently packed actor object must
    # pass the full existing verification, not give itself a newly minted hash.
    p = cv.pack(frame.view)
    rebuilt = cv.Packed(*(bridge._frozen(getattr(p, key))
                           for key in ("h", "candidates", "dmc_z", "dmc_x")))
    _array_pack_eq(frame.packed, rebuilt, "canonical recoding altered bytes")
    return bridge.verify_decision(bridge.Decision(frame.view, rebuilt, frame.schema, frame.digest))


def _argmax(model, packet):
    scores = model.score(packet)
    need(scores.shape == (len(packet.view.candidates),) and np.isfinite(scores).all(), "invalid deployment scores")
    return scores, bridge.action_for(packet, int(scores.argmax()))


def _inspect_state(model, info, clean, seed, step, counts, same_state):
    zero = bridge.capture_decision(LegalOnly(info), fraction=0., deal_seed=seed,
                                   next_step=step, mask_seed=MASK_SEED)
    masked = bridge.capture_decision(LegalOnly(info), fraction=1., deal_seed=seed,
                                     next_step=step, mask_seed=MASK_SEED)
    need(clean.digest == zero.digest and clean.view == zero.view, "p=0 differs from default legal view")
    _array_pack_eq(clean.packed, zero.packed, "p=0 changed exact bytes")
    touched = _validate_mask(clean, masked, counts)
    clean_scores, clean_action = _argmax(model, clean)
    zero_scores, zero_action = _argmax(model, zero)
    repacked_scores, repacked_action = _argmax(model, _repack(clean))
    masked_scores, masked_action = _argmax(model, masked)
    _bytes_eq(clean_scores, zero_scores, "p=0 changed scores")
    _bytes_eq(clean_scores, repacked_scores, "canonical recoding changed scores")
    need(clean_action == zero_action == repacked_action, "p=0/repack changed the selected action")
    if not touched:
        _bytes_eq(clean_scores, masked_scores, "target-free mask changed scores")
    elif counts["masked_score_repack_exact"] < 4:
        checked, selected = _argmax(model, _repack(masked))
        _bytes_eq(masked_scores, checked, "masked recoding changed scores")
        need(masked_action == selected, "masked recoding changed choice")
        counts["masked_score_repack_exact"] += 1
    counts.update(("p0_exact", "default_score_repack_exact", "seat_" + clean.view.seat,
                   "multiple_candidates" if len(clean.view.candidates) > 1 else "unique_candidate"))
    counts["changed_scores_p1"] += int(clean_scores.tobytes() != masked_scores.tobytes())
    counts["changed_greedy_action_p1"] += int(clean_action != masked_action)
    counts["target_bearing_views"] += int(touched > 0)
    counts["views_past_window"] += int(step > cv.WINDOW)
    same_state.update(canon([seed, step, clean.digest, zero.digest, masked.digest, clean_action, masked_action,
                             sha256(clean_scores.tobytes()).hexdigest(), sha256(masked_scores.tobytes()).hexdigest()])+b"\n")
    return clean_action


def _initial_fingerprint(info):
    # Referee only; agents are never given this mapping or digest.
    hands = [tuple(sorted(info.all_handcards[s])) for s in cv.SEATS]
    return digest([hands, tuple(sorted(info.three_landlord_cards))])


def _rollout(model, seed, mode, deadline, counts, same_state):
    env = native.Env(None, seed)
    start = env.reset()
    deck_sha = _initial_fingerprint(start)
    trace = sha256()
    actions = []
    steps = 0
    utility = 0.
    while not env.done:
        need(steps < STEP_LIMIT and monotonic() < deadline, "fixture step or wall-clock cap reached")
        info = env.infoset
        seat = info.player_position
        if seat == "landlord":
            view, action = _view_opponent(info)
            need(action in view.candidates, "opponent action outside typed legal catalog")
            packet_sha = digest([view.own, view.bottom, view.played, view.history, view.candidates])
        else:
            need(seat in cv.SEATS[1:], "unexpected fixed-role actor")
            if mode == "intact":
                packet = bridge.capture_decision(LegalOnly(info))
                action = _inspect_state(model, info, packet, seed, steps, counts, same_state)
            else:
                packet = bridge.capture_decision(LegalOnly(info), fraction=0. if mode == "p0" else 1.,
                                                 deal_seed=seed, next_step=steps, mask_seed=MASK_SEED)
                _, action = _argmax(model, packet)
            packet_sha = packet.digest
        need(env.acting_position == seat and list(action) in info.legal_actions,
             "attempt to send nonreferee action")
        done, utility = env.step(list(action))
        ledger = env.game.card_play_action_seq
        need(done == env.done and len(ledger) == steps+1 and ledger[-1][0] == seat
             and tuple(ledger[-1][1]) == action, "simulator did not apply chosen decision")
        need(utility in (-1., 1.) if done else utility == 0., "unexpected episode utility")
        actions.append((seat, action))
        trace.update(canon([seed, steps, seat, action, packet_sha])+b"\n")
        steps += 1
    return {"initial_deal_sha256": deck_sha, "decisions": steps, "terminated_legally": True,
            "trajectory_sha256": trace.hexdigest(), "end_utility_fixture_only": float(utility)}, actions


def _model_hash(agent):
    h = sha256()
    for name, tensor in agent.model.state_dict().items():
        value = tensor.detach().cpu().numpy()
        h.update(canon([name, list(value.shape), value.dtype.str])+b"\0"+value.tobytes())
    return h.hexdigest()


def _first_divergence(a, b):
    for i, pair in enumerate(zip(a, b)):
        if pair[0] != pair[1]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def run(receipt, deadline):
    global native, np, cv, bridge, landlord, LegalOnly, STEP_LIMIT
    require_source = (Path(__file__).resolve(), HERE/"development_landlords.py", G1/"audit.py",
                      G1/"common_view.py", G1/"common_replay.py", G1/"common_dmc.py",
                      G1/"common_e2e.py", ROOT/"doudizhu/DMC/dmc/models.py",
                      ROOT/"doudizhu/DMC/env/env.py", ROOT/"doudizhu/DMC/env/game.py",
                      ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/environment.py")
    receipt["source_sha256"] = {str(path.relative_to(ROOT)): _file_digest(path) for path in require_source}
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # setup/leaf imports only; never call the old audit entry point
    np, torch = native.np, native.torch
    import common_view as cv
    import common_replay as bridge
    import common_dmc
    import development_landlords as landlord
    from common_e2e import LegalOnly, STEP_LIMIT

    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "fixture requires CPU single thread")
    torch.use_deterministic_algorithms(True)
    receipt.update(runtime={"numpy": np.__version__, "torch": str(torch.__version__), "threads": 1},
                   actor_schema=cv.SCHEMA, opponent=landlord.SHEDDING, opponent_schema=landlord.SCHEMA)
    init = None
    all_decks = None
    for arm in ARMS:
        model = common_dmc.DmcAgent(arm, seed=INIT_SEED)
        initial_hash = _model_hash(model)
        if init is None:
            init = initial_hash
        need(initial_hash == init, "A and A+B did not have identical random initialization")
        counts = Counter()
        same_state = sha256()
        records = []
        rollout_counts = Counter()
        decks = []
        arm_receipt = {"random_initial_model_sha256": initial_hash, "paired_rollouts": records}
        receipt["arms"][arm] = arm_receipt
        for seed in DEV_SEEDS:
            original, acts = _rollout(model, seed, "intact", deadline, counts, same_state)
            zero, zero_acts = _rollout(model, seed, "p0", deadline, counts, same_state)
            masked, masked_acts = _rollout(model, seed, "p1", deadline, counts, same_state)
            need(original["initial_deal_sha256"] == zero["initial_deal_sha256"] == masked["initial_deal_sha256"],
                 "paired initial deal changed")
            need(zero == original and acts == zero_acts, "actual p=0 rollout is not exactly intact")
            split = _first_divergence(acts, masked_acts)
            if split is not None:
                need(split < min(len(acts), len(masked_acts)) and acts[split][0] == masked_acts[split][0]
                     and acts[split][0] in cv.SEATS[1:], "first use of intervention was not a farmer decision")
            else:
                need(masked["end_utility_fixture_only"] == original["end_utility_fixture_only"],
                     "identical real actions produced different final result")
            decks.append(original["initial_deal_sha256"])
            records.append({"seed": seed, "intact": original, "p0": zero, "p1": masked,
                            "first_p1_vs_intact_move_difference_step_zero_based": split})
            rollout_counts.update(("paired_deals", "exact_p0_trajectories", "terminated_p1_trajectories"))
            rollout_counts["verified_legal_actions_actually_applied"] += sum(
                p["decisions"] for p in (original, zero, masked))
            rollout_counts["p1_trajectories_with_action_divergence"] += int(split is not None)
        need(len(set(decks)) == len(DEV_SEEDS), "fresh generated development deal duplicate")
        if all_decks is None:
            all_decks = decks
        need(decks == all_decks, "development deal order not shared across methods")
        need(counts["p0_exact"] > 0 and counts["multiple_candidates"] > 0 and counts["unique_candidate"] > 0
             and counts["seat_landlord_up"] > 0 and counts["seat_landlord_down"] > 0
             and counts["untouched_padding_views"] > 0 and counts["masked_true_pass_views"] > 0
             and counts["masked_nonpass_views"] > 0 and counts["masked_score_repack_exact"] > 0,
             "insufficient same-state fixture coverage")
        need(model.updates == 0 and _model_hash(model) == initial_hash and not model.model.training,
             "training or mutation occurred during inference fixture")
        arm_receipt.update(same_state_counts=dict(counts), same_state_sha256=same_state.hexdigest(),
                           actual_rollout_counts=dict(rollout_counts), optimizer_updates=0,
                           unchanged_model_and_buffers=True)
    receipt["common_ordered_deal_sha256"] = digest(all_decks)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("codex", "grok"), required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--generated-dev-only", required=True, action="store_true")
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        parser.error("--expected-commit must be a full lowercase 40-character SHA-1")
    start = monotonic()
    receipt = {"schema": "g2-e3-common32-mask-regression-v1", "status": FAIL, "arms": {},
               "expected_commit": args.expected_commit, "git_commit": None,
               "provider_declared": args.cloud_provider, "platform": platform.system(),
               "generated_dev_only": True, "device": "cpu", "simulation": "fresh generated developmental seed domain",
               "train_or_release": False, "checkpoint_reads": 0, "old_audit_entry_invocations": 0,
               "trained_arms": 0, "mask_definition": "full teammate payload, including passes",
               "scope": "plumbing only with randomly initialized A/A+B, no policy-performance inference"}
    try:
        need(receipt["platform"] == "Linux", "only execute on approved Linux cloud CPU")
        receipt["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, timeout=8,
            check=True, capture_output=True, text=True).stdout.strip()
        need(receipt["git_commit"] == args.expected_commit, "source commit differs from expected")
        run(receipt, deadline=start+115.)
        receipt["status"] = PASS
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    receipt["elapsed_seconds"] = round(monotonic()-start, 6)
    print(canon(receipt).decode("ascii"))
    return 0 if receipt["status"] == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
