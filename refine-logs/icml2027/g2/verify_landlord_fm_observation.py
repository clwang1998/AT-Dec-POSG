"""Cloud-only untrained F/M interface witness on a constructed development deck.

A legal action construction, to be verified on the future authorized cloud
run, differs only in an old 4/5 ordering. Nothing here fits or evaluates a
trained opponent. No deck files or existing audits are used.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
import json
import platform
import re
import subprocess
import sys


sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G1 = HERE.parent / "g1"
ROOT = HERE.parents[2]
DEV_CONSTRUCTION_SEED = 2_714_890_101
PASS = "PASS_E3_LANDLORD_FM_DEVELOPMENT_FIXTURE_ONLY"
FAIL = "FAIL_E3_LANDLORD_FM_DEVELOPMENT_FIXTURE_ONLY"


def need(ok, why):
    if not bool(ok):
        raise ValueError(why)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


class CountedLegalProjection:
    """The six live fields only; count reads and reject forbidden attributes."""

    __slots__ = ("_values", "reads")
    ALLOWED = ("player_position", "player_hand_cards", "three_landlord_cards",
               "played_cards", "card_play_action_seq", "legal_actions")

    def __init__(self, info):
        self._values = {key: getattr(info, key) for key in self.ALLOWED}
        self.reads = Counter()

    def __getattr__(self, key):
        if key not in self._values:
            raise AssertionError("referee boundary attempted nonpublic/private source read: " + key)
        self.reads[key] += 1
        return self._values[key]


def _generated_deck(np, fm):
    rng = np.random.default_rng(DEV_CONSTRUCTION_SEED)
    remaining = [r for r, n in zip(fm.RANKS, fm.CAPACITIES) for _ in range(n)]
    # Simulator deck order is landlord(20), up(17), down(17). Seeded fill
    # conditions only on one required landlord three and down's 4,5,6.
    for value in (3, 4, 5, 6):
        remaining.remove(value)
    rng.shuffle(remaining)
    return [3, *remaining[:19], *remaining[19:36], 4, 5, 6, *remaining[36:]]


def _legal_prefix(native, fm, deck, order):
    env = native.Env(None, DEV_CONSTRUCTION_SEED)
    env.reset(deck_cards=deck)
    scripted = ((3,), (order[0],), (), (), (order[1],), (), (), (6,), ())
    for step, action in enumerate(scripted):
        info = env.infoset
        seat = fm.TURN[step % 3]
        need(env.acting_position == seat == info.player_position and list(action) in info.legal_actions,
             f"constructed prefix is not legal at step {step}")
        done, utility = env.step(list(action))
        tail = env.game.card_play_action_seq[-1]
        need(not done and utility == 0.0 and tail[0] == seat and tuple(tail[1]) == action,
             "constructed prefix was not actually applied")
    need(env.acting_position == "landlord", "witness did not stop at a landlord decision")
    legal = CountedLegalProjection(env.infoset)
    frame = fm.capture_referee(legal)
    need(legal.reads == Counter({key: 1 for key in CountedLegalProjection.ALLOWED}),
         "referee projection did not use exactly one read of each field")
    return frame, legal


def _fixed_scores(np, observation_pack):
    # A fixed deterministic diagnostic function, not a trained policy. Exact
    # array comparisons are the access check even if decisions happen to tie.
    timeline_weight = np.arange(1, 33, dtype=np.float64)[:, None]
    payload_weight = np.arange(1, 55, dtype=np.float64)[None, :]
    offset = float(np.sum(observation_pack.history[:, 4:]*timeline_weight*payload_weight))
    return observation_pack.candidates @ np.arange(1, 55, dtype=np.float64) + offset


def _deny_attr(obj, field):
    try:
        getattr(obj, field)
    except AttributeError:
        return
    raise ValueError("unexpected extra actor channel: " + field)


def run(receipt):
    sources = (Path(__file__).resolve(), HERE/"landlord_fm_observation.py", HERE/"development_landlords.py",
               G1/"audit.py", ROOT/"doudizhu/DMC/env/game.py",
               ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/environment.py")
    receipt["source_sha256"] = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in sources}
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # module setup only; do not execute the old audit
    import landlord_fm_observation as fm

    np, torch = native.np, native.torch
    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "fixture requires CPU single thread")
    deck = _generated_deck(np, fm)
    left, legal_l = _legal_prefix(native, fm, deck, (4, 5))
    right, _ = _legal_prefix(native, fm, deck, (5, 4))
    left_audit, right_audit = fm.audit_projection(left), fm.audit_projection(right)

    f_left, f_right = (fm.project(p, fraction=0) for p in (left, right))
    m_left, m_right = (fm.project(p, fraction=1) for p in (left, right))
    left_pack, right_pack, mask_left, mask_right = map(fm.pack, (f_left, f_right, m_left, m_right))
    need(f_left != f_right and m_left == m_right and f_left.candidates == f_right.candidates,
         "actual witnesses must separate only the original farmer order")
    need(left_pack.snapshot.tobytes() == right_pack.snapshot.tobytes() == mask_left.snapshot.tobytes()
         == mask_right.snapshot.tobytes() and left_pack.candidates.tobytes() == right_pack.candidates.tobytes()
         == mask_left.candidates.tobytes() == mask_right.candidates.tobytes(), "shared snapshot/candidate bytes differ")
    need(left_pack.history.tobytes() != right_pack.history.tobytes()
         and mask_left.history.tobytes() == mask_right.history.tobytes(), "F/M numeric history separation failed")
    need(left_audit["intact_sha256"] == left_audit["zero_sha256"]
         and right_audit["intact_sha256"] == right_audit["zero_sha256"], "zero ablation changed digest")
    for a in (left_audit, right_audit):
        need(a["erased_slots"] == 6 and a["erased_real_passes"] == 3 and a["untouched_padding"] == 23,
             "witness failed padding/pass/erasure coverage")
    case_l, case_r = _fixed_scores(np, left_pack), _fixed_scores(np, right_pack)
    m_case_l, m_case_r = _fixed_scores(np, mask_left), _fixed_scores(np, mask_right)
    need(case_l.tobytes() != case_r.tobytes() and m_case_l.tobytes() == m_case_r.tobytes()
         and case_l.tobytes() == _fixed_scores(np, fm.pack(fm.project(left, fraction=0, targets=()))).tobytes(),
         "fixed function did not distinguish F / preserve zero / identify M")
    need(fm.choose_action(m_left, int(m_case_l.argmax())) in f_left.candidates,
         "frozen function selected action outside referee catalog")

    mutable_cards = legal_l._values["card_play_action_seq"]
    need(isinstance(mutable_cards, list) and len(mutable_cards) == 9, "unexpected live source sequence type")
    mutable_cards.clear()  # Deliberately mutate the abandoned simulator boundary in place.
    need(fm.project(left, fraction=0) == f_left and fm.project(left, fraction=1) == m_left
         and not mutable_cards, "source reference survived immutable projection")
    schema_fields = [field.name for field in fields(m_left)]
    need(schema_fields == ["own", "bottom", "played", "trace", "candidates"], "unexpected model field")
    forbidden = ("infoset", "raw", "last_move", "last_two_moves", "all_handcards", "teacher_x", "mode",
                 "mask_seed", "deal_seed", "training_team", "candidate_generator", "history", "_intact", "__dict__")
    for packet in (f_left, m_left):
        for field in forbidden:
            _deny_attr(packet, field)
    for tensor in (mask_left.snapshot, mask_left.history, mask_left.candidates):
        try:
            tensor.setflags(write=True)
        except ValueError:
            continue
        raise ValueError("model-facing tensor can be mutated")
    try:
        fm.project(left, fraction=1, targets=(23,))  # first occupied event is own landlord lead
    except ValueError:
        pass
    else:
        raise ValueError("mask accepts a forbidden own event")

    receipt.update(runtime={"numpy": np.__version__, "torch": str(torch.__version__)}, sampled_development_decks=1,
                   legal_prefixes=2, legal_moves_applied=18, witness_decision_step_zero_based=9,
                   constructed_deal_sha256=digest(deck), actor_schema=fm.SCHEMA, model_fields=schema_fields,
                   left=left_audit, right=right_audit,
                   intact_distinct_masked_identical=True, fixed_function_zero_mask_and_fm_checked=True,
                   forbidden_actor_attributes_checked=len(forbidden), scope="typed interface only, never robust payoff evidence")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", required=True, choices=("grok", "codex"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--generated-dev-only", required=True, action="store_true")
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        parser.error("--expected-commit must be a full lowercase 40-character SHA-1")
    receipt = {"schema": "e3-landlord-fm-interface-fixture-v1", "status": FAIL,
               "provider_declared": args.cloud_provider, "expected_commit": args.expected_commit,
               "git_commit": None, "generated_dev_only": True, "device": "cpu",
               "weights_loaded": 0, "optimizer_updates": 0, "formal_training_or_release": False}
    try:
        need(platform.system() == "Linux", "only execute in approved Linux cloud CPU")
        receipt["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, timeout=8,
            capture_output=True, text=True, check=True).stdout.strip()
        need(receipt["git_commit"] == args.expected_commit, "source commit mismatch")
        run(receipt)
        receipt["status"] = PASS
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0 if receipt["status"] == PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
