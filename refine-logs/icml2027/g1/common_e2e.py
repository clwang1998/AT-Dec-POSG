"""Cloud-only common32 action/replay/learner/checkpoint/deployment acceptance."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.dont_write_bytecode = True

TRAIN_DEV = (261206131, 261206132)
DEPLOY_DEV = (261206153,)
ARMS = ("h", "belief", "dmc_a", "dmc_ab")
INIT = 261206099
STEP_LIMIT = 180  # engine maximum: up to 54 non-pass moves + at most two passes each
FARMERS = ("landlord_up", "landlord_down")
PUBLIC_FIELDS = frozenset((
    "player_position", "player_hand_cards", "three_landlord_cards",
    "played_cards", "card_play_action_seq", "legal_actions",
))


class LegalOnly:
    def __init__(self, info):
        self._fields = {name: getattr(info, name) for name in PUBLIC_FIELDS}

    def __getattr__(self, attr):
        if attr not in self._fields:
            raise AssertionError(f"actor tried to read training-only data: {attr}")
        return self._fields[attr]


def need(condition, why):
    if not condition:
        raise AssertionError(why)


def add_arrays(digest, *arrays):
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str((a.shape, a.dtype.str)).encode("ascii") + b"\0")
        digest.update(a.tobytes())


def frozen_copy(a):
    a = np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def scripted_landlord(info):
    """A fixed legal, weak policy to exercise plumbing; not a scientific baseline."""
    actions = {tuple(action) for action in info.legal_actions}
    if () in actions:
        return ()
    return min(actions, key=lambda a: (len(a), a))


def _applied(env, seat, action, step):
    ledger = env.game.card_play_action_seq
    need(len(ledger) == step+1 and ledger[-1][0] == seat and tuple(ledger[-1][1]) == action,
         "action mapping diverged before environment applied the move")


def _native_dmc(frame, info, action, index):
    """A same-candidate, true legacy tensor fixture, never an input to score()."""
    legacy = native.get_obs(info)
    j = next(i for i, a in enumerate(legacy["legal_actions"]) if tuple(sorted(a)) == action)
    z, x = (frozen_copy(legacy[k][j]) for k in ("z_batch", "x_batch"))
    p = frame.packed
    need(z.shape == p.dmc_z[index].shape and x.shape == p.dmc_x[index].shape and
         z.dtype == p.dmc_z.dtype and x.dtype == p.dmc_x.dtype,
         "legacy negative control must have the same native dtype and shape")
    np.testing.assert_array_equal(z[0], p.dmc_z[index, 0])
    if np.array_equal(z, p.dmc_z[index]) and np.array_equal(x, p.dmc_x[index]):
        return None
    return z, x


def score(agent, frame):
    vals = agent.score(frame)
    need(vals.shape == (len(frame.view.candidates),) and np.isfinite(vals).all(),
         "actor returned invalid candidate scores")
    return vals


def _counterfactual(agent, info, frame, original_scores, seed, step, counts):
    zero = bridge.capture_decision(LegalOnly(info), fraction=0, deal_seed=seed, next_step=step)
    need(frame.digest == zero.digest, "explicit p=0 altered actor input")
    np.testing.assert_array_equal(original_scores, score(agent, zero))
    counts["p0_scoring_checks"] += 1
    alternative = native.hidden_swap(info)
    if alternative is None:
        return False
    altered = bridge.capture_decision(LegalOnly(alternative))
    need(frame.digest == altered.digest, "private repartition changed actor input")
    np.testing.assert_array_equal(original_scores, score(agent, altered))
    counts["private_swap_scoring_checks"] += 1
    return True


def _capture_team(agent, arm, seed, stats, digest, samples, negatives, training):
    e = native.Env(None, seed)
    e.reset()
    seen_set = set()
    examples = []
    privileged_pairs = set()
    utility = 0.0
    step = 0
    is_dmc = arm.startswith("dmc_")
    while not e.done:
        need(step < STEP_LIMIT, "unbounded episode")
        info = e.infoset
        seat = info.player_position
        need(seat == e.acting_position, "engine seat drift")
        if seat == "landlord":
            action = scripted_landlord(info)
        else:
            frame = bridge.capture_decision(LegalOnly(info))
            bridge.verify_decision(frame)
            vals = score(agent, frame)
            selected = int(vals.argmax())
            action = bridge.action_for(frame, selected)
            # On the reload episode, this is the actual production deployment
            # wrapper dictating the environment action, not a parallel evaluator.
            if not training:
                action = bridge.deploy_action(agent, frame)
                need(action == frame.view.candidates[selected], "deployment order differs")
            need(list(action) in info.legal_actions, "scored candidate isn't legal")
            stats[seat] += 1
            stats["multi_candidate_decisions"] += int(len(frame.view.candidates) > 1)
            if seat not in seen_set:
                seen_set.add(seat)
                samples.setdefault(seat, frame)
            if seat not in privileged_pairs and _counterfactual(
                    agent, info, frame, vals, seed, step, stats):
                privileged_pairs.add(seat)
            if training:
                if is_dmc:
                    if negatives[0] is None:
                        legacy = _native_dmc(frame, info, action, selected)
                        if legacy is not None:
                            negatives[0] = (len(examples), seed, legacy)
                    private = dmc.labels(info, action)
                    examples.append((frame, selected, private))
                else:
                    private = None
                    if arm == "belief":
                        teammate = native.E.teammate_position(seat)
                        private = tuple(map(int, native.BEL.training_target(info.all_handcards[teammate])))
                    examples.append((frame, selected, bridge.critic_features(info), private))
            digest.update(json.dumps(
                [seed, step, seat, action, frame.digest], separators=(",", ":")
            ).encode("ascii") + b"\n")
        done, utility = e.step(list(action))
        _applied(e, seat, action, step)
        need(done == e.done, "terminated without recording reward")
        stats["environment_decisions"] += 1
        step += 1
    need(set(FARMERS) == seen_set, "development deal missed a farmer seat")
    need(abs(utility) == 1.0, "unexpected fixed-role team utility")
    if not training:
        return []

    if is_dmc:
        rows = [bridge.make_dmc_row(f, i, utility=utility, labels=y) for f, i, y in examples]
        for (f, i, _), r in zip(examples, rows):
            need(r.frame is f and r.index == i and r.schema == bridge.SCHEMA, "DMC replay lost provenance")
            np.testing.assert_array_equal(r.z, f.packed.dmc_z[i])
            np.testing.assert_array_equal(r.x, f.packed.dmc_x[i])
            stats["exact_acting_to_replay_rows"] += 1
        return rows

    rows = []
    for i, (f, chosen, critic, target) in enumerate(examples):
        terminal = i+1 == len(examples)
        nxt, _, next_critic, _ = (None, None, None, None) if terminal else examples[i+1]
        r = bridge.make_h_row(
            f, chosen, reward=utility if terminal else 0.0, next_frame=nxt,
            critic=critic, next_critic=next_critic, label=target,
        )
        need(r.frame is f and r.next_frame is nxt and r.index == chosen and
             r.terminal == terminal and r.schema == bridge.SCHEMA,
             "H/Belief replay lost current/next provenance")
        if not terminal:
            np.testing.assert_array_equal(r.next_frame.packed.h, nxt.packed.h)
            np.testing.assert_array_equal(r.next_frame.packed.candidates, nxt.packed.candidates)
            stats["exact_next_replay_rows"] += 1
        need((r.label is not None) == (arm == "belief"), "private-label arm boundary violated")
        if r.label is not None:
            need(r.label == target, "Belief replay altered supervised rank counts")
            stats["training_only_rank_labels"] += 1
        stats["exact_acting_to_replay_rows"] += 1
        rows.append(r)
    return rows


def _select_batch(rows):
    # Preserve a nonterminal and terminal row for both protocols; select
    # deliberately by seat as a plumbing test, not a statistical sampler.
    out = []
    for seat in FARMERS:
        group = [r for r in rows if r.frame.view.seat == seat]
        need(len(group) >= 2, "not enough replay rows to exercise each seat")
        for r in (group[0], group[len(group)//2]):
            if all(prev is not r for prev in out):
                out.append(r)
    if hasattr(rows[-1], "terminal"):
        for r in (next(r for r in rows if not r.terminal), rows[-1]):
            if all(prev is not r for prev in out):
                out.append(r)
    return out


def _tensor_cpu(t):
    need(t.device.type == "cpu", "learner received non-CPU tensors")
    return t.detach().numpy().copy()


def _clone_dmc_call(_module, args, kwargs, *, calls):
    need(len(args) == 2 and kwargs.get("coord_input") is None,
         "DMC learner used a noncanonical state input")
    calls.append((_tensor_cpu(args[0]), _tensor_cpu(args[1])))


def _clone_h_call(_module, args, *, calls):
    need(len(args) == 3, "H/Belief actor received an extra argument")
    calls.append(tuple(map(_tensor_cpu, args)))


def _test_negative(agent, mutant, reason_fragment):
    calls = []
    def check_call(*_):
        calls.append(True)
    hook = agent.model.register_forward_pre_hook(check_call)
    start = agent.updates
    before = _model_hash(agent.model, include_buffers=True)
    try:
        try:
            agent.update([mutant])
        except ValueError as error:
            need(reason_fragment in str(error), f"wrong rejection reason: {error}")
            reason = str(error)
        else:
            raise AssertionError("DMC learner accepted legacy or corrupted input")
    finally:
        hook.remove()
    need(not calls and agent.updates == start and
         before == _model_hash(agent.model, include_buffers=True),
         "learner ran forward/update or changed state before rejecting old payload")
    return reason


def _update(agent, arm, batch):
    before = agent.updates
    if arm.startswith("dmc_"):
        calls = []
        hook = agent.model.register_forward_pre_hook(
            lambda m, a, kw: _clone_dmc_call(m, a, kw, calls=calls), with_kwargs=True,
        )
        try:
            stats = agent.update(batch)
        finally:
            hook.remove()
        need(len(calls) == 1, "unexpected GeneralModel learner forward count")
        actual_z, actual_x = calls[0]
        np.testing.assert_array_equal(actual_z, np.stack([r.z for r in batch]))
        np.testing.assert_array_equal(actual_x, np.stack([r.x for r in batch]))
        dig = sha256()
        add_arrays(dig, actual_z, actual_x)
        parity = {"learner_exact_rows": len(batch), "actual_learner_batch_sha256": dig.hexdigest()}
    else:
        curr, nxt = [], []
        with agent.actor.register_forward_pre_hook(lambda m, a: _clone_h_call(m, a, calls=curr)), \
                agent.learner.target_actor.register_forward_pre_hook(lambda m, a: _clone_h_call(m, a, calls=nxt)):
            stats = agent.update(batch)
        need(len(curr) == len(nxt) == 1, "unexpected actor or target learner forward count")
        for calls, next_side in ((curr, False), (nxt, True)):
            obs, candidates, mask = calls[0]
            need(obs.shape == (len(batch), cv.H_DIM), "learner plane dimensions changed")
            need(mask.dtype == np.bool_, "learner candidate mask is not bool")
            for j, row in enumerate(batch):
                frame = row.next_frame if next_side else row.frame
                if frame is None:
                    need(next_side and row.terminal and not obs[j].any() and
                         mask[j].sum() == 1 and not candidates[j, mask[j]].any(),
                         "terminal must not feed a real future decision")
                    continue
                np.testing.assert_array_equal(obs[j], frame.packed.h)
                need(int(mask[j].sum()) == len(frame.view.candidates), "learner mask changed candidate count")
                np.testing.assert_array_equal(candidates[j, mask[j]], frame.packed.candidates)
        dig = sha256()
        add_arrays(dig, *curr[0], *nxt[0])
        parity = {"learner_exact_current_rows": len(batch),
                  "learner_exact_nonterminal_next_rows": sum(not r.terminal for r in batch),
                  "actual_learner_batch_sha256": dig.hexdigest()}
    need(agent.updates == before+1, "learner update counter did not advance exactly once")
    need(isinstance(stats, dict), "learner receipt must be JSON-compatible")
    # Strict JSON check prevents accepting NaN losses or tensor objects.
    json.dumps(stats, allow_nan=False)
    return {"learner_stats": stats, **parity}


def _model_hash(model, *, include_buffers=False):
    dig = sha256()
    items = model.state_dict().items() if include_buffers else model.named_parameters()
    for name, value in items:
        dig.update(name.encode() + b"\0")
        add_arrays(dig, _tensor_cpu(value))
    return dig.hexdigest()


def _run_arm(arm, folder):
    is_dmc = arm.startswith("dmc_")
    cls = dmc.DmcAgent if is_dmc else maddpg.HAgent
    agent = cls(arm, seed=INIT)
    model = agent.model if is_dmc else agent.actor
    train_counts, deploy_counts = Counter(), Counter()
    walk, deploy_walk = sha256(), sha256()
    hand_samples, deploy_samples = {}, {}
    negative, rows, blocks = [None], [], {}
    for seed in TRAIN_DEV:
        start = len(rows)
        block = _capture_team(agent, arm, seed, train_counts, walk, hand_samples, negative, True)
        blocks[seed] = (start, len(block))
        rows.extend(block)
    need(len(rows) == train_counts["exact_acting_to_replay_rows"] and len(rows) > 0,
         "not every logged farmer decision made it to replay")
    need(train_counts["private_swap_scoring_checks"] >= len(TRAIN_DEV), "insufficient hidden exchanges")
    rejects = {}
    if is_dmc:
        need(negative[0] is not None, "missing genuine old-shaped native tensor fixture")
        local_idx, seed, (z, x) = negative[0]
        offset, span = blocks[seed]
        need(0 <= local_idx < span, "native fixture not aligned to recorded candidate")
        sample = rows[offset+local_idx]
        rejects["legacy_schema"] = _test_negative(
            agent, replace(sample, schema="native-dmc-legacy"), "legacy or wrong DMC replay schema")
        rejects["native_xz_falsely_claiming_common32"] = _test_negative(
            agent, replace(sample, z=z, x=x), "differs from exact deployed actor input")
        rejects["tampered_selected_digest"] = _test_negative(
            agent, replace(sample, selected_input_sha256="0"*64), "selected input digest changed")
        empty_hand = (0.0,) * 54
        need(any(sample.labels.secondary), "bad hidden-hand fixture was already empty")
        corrupted = replace(sample.labels, secondary=empty_hand, receiver=empty_hand)
        rejects["privileged_hand_conflicts_with_public_ledger"] = _test_negative(
            agent, replace(sample, labels=corrupted), "disagree with the pre-action public ledger")
    before = _model_hash(model)
    batch = _select_batch(rows)
    native.torch.manual_seed(INIT)
    update = _update(agent, arm, batch)
    after = _model_hash(model)
    need(before != after, "real learner update did not change parameters")
    if is_dmc:
        coord = update["learner_stats"]["head_grad_norms"]
        expect = arm == "dmc_ab"
        need(update["learner_stats"]["coord_loss_enabled"] == expect and
             all((coord[head] > 0) == expect for head in ("coord_sender_head", "coord_receiver_head")),
             "DMC A/A+B treatment did not control coordination-head gradients")
    path = folder / (arm+".pt")
    expected = {seat: score(agent, f) for seat, f in hand_samples.items()}
    agent.save(path)
    loaded = cls.load(path, arm=arm)
    for seat, f in hand_samples.items():
        np.testing.assert_array_equal(expected[seat], score(loaded, f))
    for seed in DEPLOY_DEV:
        _capture_team(loaded, arm, seed, deploy_counts, deploy_walk, deploy_samples, [None], False)
    return {"training_development_counts": dict(sorted(train_counts.items())),
            "training_decision_sha256": walk.hexdigest(), "replay_rows": len(rows),
            "rejected_legacy_or_tampered": rejects, "learner_update": update,
            "model_state_before_sha256": before, "model_state_after_sha256": after,
            "development_updates": agent.updates, "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
            "checkpoint_reload_exactly_matched_both_seats": set(hand_samples) == set(FARMERS),
            "post_reload_deployment_counts": dict(sorted(deploy_counts.items())),
            "post_reload_decision_sha256": deploy_walk.hexdigest()}


def run(provider):
    if platform.system() != "Linux":
        raise RuntimeError("run this acceptance only on an approved Linux cloud CPU")
    # The native module initializes imports and an environment class only.
    # Do not run its audit; the new acceptance derives fresh deals in memory.
    global native, np, cv, bridge, dmc, maddpg
    import audit as native
    native.load()
    np = native.np
    import common_view as cv
    import common_replay as bridge
    import common_dmc as dmc
    import common_maddpg as maddpg
    need(not native.torch.cuda.is_available(), "GPU is visible in this CPU-only acceptance")
    need(native.torch.get_num_threads() == 1, "expected a single CPU thread for reproducibility")
    start = time.perf_counter()
    with TemporaryDirectory(prefix="g1-common32-dev-only-") as tmp:
        arms = {arm: _run_arm(arm, Path(tmp)) for arm in ARMS}
    return {
        "status": "PASS_COMMON32_E2E_DEVELOPMENT",
        "scope": "fixed role, generated development only; no formal training or win-rate evaluation",
        "provider": provider, "device": "cpu", "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=native.ROOT, text=True).strip(),
        "schema": bridge.SCHEMA, "python": platform.python_version(),
        "numpy": np.__version__, "torch": str(native.torch.__version__),
        "training_development_seeds": TRAIN_DEV, "reload_deployment_development_seeds": DEPLOY_DEV,
        "initialization_seed": INIT, "independent_arm_receipts": arms,
        "elapsed_seconds": round(time.perf_counter()-start, 3),
        "boundaries": [
            "No legacy/native audit executed.",
            "No external weights, existing checkpoints, or sealed deal files opened.",
            "Checkpoints were created and reloaded only inside isolated temp output.",
            "One small real learner update per arm is a plumbing check, not formal training.",
        ],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("codex", "grok"), required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.cloud_provider), indent=2, sort_keys=True, allow_nan=False))
