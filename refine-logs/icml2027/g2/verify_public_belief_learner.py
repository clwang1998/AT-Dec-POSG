"""Cloud CPU only: two tiny generated-dev learner guard updates per public-belief arm."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

sys.dont_write_bytecode = True
from verify_maddpg_v2 import (  # helpers only, never the old verifier's run/seeds
    add_arrays, canonical, checked_step, init_deal, model_hash, need, tensor_cpu, verify_forwards,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
TRAIN_SEED, RELOAD_SEED = 2_701_610_211, 2_701_610_251
INIT_SEED, UPDATE_SEED = 27_016_201, 27_016_202
SCHEMA = "g2-common32-public-belief-learner-guard-v1"
EXPECTED = {"actor_policy_adam": 1, "critic_adam": 1, "actor_belief_adam": 0, "total": 2}


def fixture(native, bridge, e2e):
    env, initial = init_deal(native.Env, TRAIN_SEED, e2e.FARMERS)
    rng = native.np.random.default_rng([TRAIN_SEED, INIT_SEED])
    examples, trace = [], sha256()
    t = 0
    while not env.done:
        need(t < e2e.STEP_LIMIT, "generated replay fixture exceeded its step bound")
        info, frame = env.infoset, None
        seat = info.player_position
        if seat == "landlord":
            action = e2e.scripted_landlord(info)
        else:
            frame = bridge.capture_decision(e2e.LegalOnly(info))
            selected = int(rng.integers(len(frame.view.candidates)))
            action = bridge.action_for(frame, selected)
            friend = native.E.teammate_position(seat)
            label = tuple(map(int, native.BEL.training_target(info.all_handcards[friend])))
            examples.append((frame, selected, bridge.critic_features(info), label))
        trace.update((canonical((t, seat, action, frame.digest if frame is not None else None)) + "\n").encode("ascii"))
        utility = checked_step(env, action, seat, t)
        t += 1
    selected = [next(i for i, row in enumerate(examples[:-1]) if row[0].view.seat == seat) for seat in e2e.FARMERS]
    selected = sorted((*selected, len(examples)-1))
    need(len(set(selected)) == 3 and utility in (-1., 1.), "fixture requires two live rows and one terminal")
    return examples, selected, utility, {"seed": TRAIN_SEED, "initial_sha256": initial,
                                         "trajectory_sha256": trace.hexdigest(), "decisions": t,
                                         "fixture_farmer_rows": len(examples), "selected_row_indices": selected}


def matched_rows(bridge, examples, selected, utility, variant):
    out = []
    for i in selected:
        frame, action, critic, label = examples[i]
        terminal = i == len(examples)-1
        nxt, _, nxt_critic, _ = (None, None, None, None) if terminal else examples[i+1]
        out.append(bridge.make_h_row(frame, action, reward=utility if terminal else 0.,
                                     next_frame=nxt, critic=critic, next_critic=nxt_critic,
                                     label=None if variant == "p0" else label))
    return out


def forwarded(calls):
    def capture(_module, args, kw):
        need(len(args) == 3 and not kw, "actor received noncanonical forward arguments")
        calls.append(tuple(map(tensor_cpu, args)))
    return capture


def checked_update(native, agent, rows, seed):
    torch = native.torch
    learner = agent.learner
    current, future, future_critic, steps, rank_gradients = [], [], [], [], []

    def capture_rank(_module, _args, output):
        # First forward is the separate sparse-supervision graph, then the
        # policy's own rank branch. A gradient on #0 cannot be from policy loss.
        index = len(rank_gradients)
        rank_gradients.append(None)
        def record(grad):
            a = tensor_cpu(grad)
            need(native.np.isfinite(a).all(), "nonfinite public belief rank output gradient")
            rank_gradients[index] = float(native.np.linalg.norm(a.astype(native.np.float64)))
        output.register_hook(record)

    count = agent.updates
    torch.manual_seed(seed)
    with ExitStack() as scope:
        def hook(handle):
            scope.callback(handle.remove)
        hook(agent.actor.register_forward_pre_hook(forwarded(current), with_kwargs=True))
        hook(learner.target_actor.register_forward_pre_hook(forwarded(future), with_kwargs=True))
        hook(learner.target_critic.register_forward_pre_hook(lambda _m, a: future_critic.append(a[0].shape[0])))
        hook(learner.critic_optimizer.register_step_post_hook(lambda *_: steps.append("critic")))
        hook(learner.actor_optimizer.register_step_post_hook(lambda *_: steps.append("actor")))
        if agent.actor.rank_head is not None:
            hook(agent.actor.rank_head.register_forward_hook(capture_rank))
        stats = agent.update(rows)
    need(steps == ["critic", "actor"] and agent.updates == count+1, "optimizer post-step hooks disagree with V2")
    need(stats["optimizer_steps"] == EXPECTED and
         stats["cumulative_optimizer_steps"] == {k: v*(count+1) for k, v in EXPECTED.items()} and
         stats["belief_substeps"] == stats["belief_loss_substeps"] == 0 and
         stats["target_actor_updates"] == stats["target_critic_updates"] == 1,
         "reported optimizer or target accounting mismatch")
    need(len(current) == 1, "expected one current-policy forward")
    verify_forwards(native.np, rows, current[0], successor=False)
    live = [row for row in rows if not row.terminal]
    need(len(future) == int(bool(live)) and future_critic == ([len(live)] if live else []),
         "target network received a terminal row or missed a real successor")
    if live:
        verify_forwards(native.np, live, future[0], successor=True)
    need(stats["target_forward_rows"] == len(live) and not stats["terminal_target_forward_rows"]
         and stats["terminal_zero_continuation_rows"] == len(rows)-len(live), "reported terminal accounting mismatch")
    if not live:
        need(stats["target_q_mean"] == sum(row.reward for row in rows)/len(rows), "terminal target is not exact reward")
    if agent.variant == "p0":
        need(not rank_gradients and stats["belief_loss"] is None and
             not stats["belief_loss_in_actor_objective"], "P0 unexpectedly used a private-label objective")
    else:
        # Terminal truth may be fully forced by the ledger, legitimately
        # yielding zero CE gradient. The mixed batch must have nontrivial CE.
        need(len(rank_gradients) == 2 and rank_gradients[0] is not None and
             (not live or rank_gradients[0] > 0.) and stats["belief_loss_in_actor_objective"],
             "no gradient from the sparse supervision branch")
    digest = sha256()
    add_arrays(digest, *current[0])
    for call in future:
        add_arrays(digest, *call)
    return {"post_step_calls": steps, "target_actor_calls": len(future), "target_critic_batch_sizes": future_critic,
            "actor_packet_sha256": digest.hexdigest(), "private_ce_gradient_l2": rank_gradients[0] if rank_gradients else None,
            "actual_learner_stats": stats}


def snapshot(torch, agent):
    learner = agent.learner
    digest = sha256()

    def hash_nested(value):
        if torch.is_tensor(value):
            add_arrays(digest, tensor_cpu(value))
        elif isinstance(value, dict):
            for key, item in value.items():
                hash_nested(key)
                hash_nested(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                hash_nested(item)
        else:
            digest.update(canonical(value).encode("ascii") + b"\0")

    for model in (agent.actor, learner.critic, learner.target_actor, learner.target_critic):
        hash_nested(model_hash(model))
        for p in model.parameters():
            hash_nested(p.grad)
    hash_nested(learner.actor_optimizer.state_dict())
    hash_nested(learner.critic_optimizer.state_dict())
    hash_nested(agent.optimizer_step_counts)
    hash_nested(agent.updates)
    hash_nested(torch.random.get_rng_state())
    return digest.hexdigest()


def expect_value_error(call, fragment):
    try:
        call()
    except ValueError as error:
        need(fragment in str(error), f"wrong rejection reason: {error}")
        return str(error)
    raise AssertionError("unsafe fixture was accepted")


def malformed_label_guard(torch, agent, row, valid_label):
    if agent.variant == "p0":
        changed, fragment = valid_label, "must not receive a belief training label"
    else:
        # Structurally valid and below unseen caps, but a missing teammate
        # card violates the deeper check inside actor.supervised_terms.
        changed = list(valid_label)
        changed[next(i for i, count in enumerate(changed) if count)] -= 1
        changed, fragment = tuple(changed), "total disagrees with the public teammate size"
    before = snapshot(torch, agent)
    reason = expect_value_error(lambda: agent.update([replace(row, label=changed)]), fragment)
    after = snapshot(torch, agent)
    need(before == after, "rejected label changed weights, gradients, Adam state, counters or learner RNG")
    return {"reason": reason, "unchanged_learner_sha256": after}


def reload_guard(native, e2e, bridge, agent, folder, train_initial, variants):
    ckpt = folder / f"{agent.variant}.pt"
    agent.save(ckpt)
    wrong = next(v for v in variants if agent.variant != v)
    rejection = expect_value_error(lambda: type(agent).load(ckpt, variant=wrong), "wrong or unstamped")
    reload = type(agent).load(ckpt, variant=agent.variant)
    need(reload.variant == agent.variant and not hasattr(reload, "learner"), "reload is not variant-isolated actor-only")
    env, initial = init_deal(native.Env, RELOAD_SEED, e2e.FARMERS)
    need(initial != train_initial, "fresh reload deal duplicates the replay fixture")
    counts, digest, t = Counter(), sha256(), 0
    while not env.done and len(counts) < len(e2e.FARMERS):
        need(t < e2e.STEP_LIMIT, "no new development deployment for both seats")
        info = env.infoset
        seat = info.player_position
        if seat == "landlord":
            action = e2e.scripted_landlord(info)
        else:
            frame = bridge.capture_decision(e2e.LegalOnly(info))
            scores, p = reload.score(frame), reload.rank_probabilities(frame)
            native.np.testing.assert_array_equal(scores, agent.score(frame))
            native.np.testing.assert_array_equal(p, agent.rank_probabilities(frame))
            add_arrays(digest, scores, p)
            action = bridge.deploy_action(reload, frame)
            need(action == frame.view.candidates[int(scores.argmax())], "reload changed selected candidate")
            counts[seat] += 1
        checked_step(env, action, seat, t)
        t += 1
    need(set(counts) == set(e2e.FARMERS), "reload did not touch both farmer seats")
    return {"seed": RELOAD_SEED, "initial_sha256": initial, "checkpoint_sha256": sha256(ckpt.read_bytes()).hexdigest(),
            "exact_score_and_probability_checks_by_seat": dict(counts),
            "deployed_outputs_sha256": digest.hexdigest(), "wrong_variant_rejection": rejection}


def run(receipt):
    receipt["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = (Path(__file__).resolve(), *(HERE/name for name in
               ("public_belief_maddpg.py", "public_belief_actor.py", "common_maddpg_v2.py", "verify_maddpg_v2.py")),
               *(G1/name for name in ("audit.py", "common_e2e.py", "common_maddpg.py", "common_view.py", "common_replay.py")),
               *(ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg"/name for name in
                 ("agent.py", "encoding.py", "environment.py", "networks.py", "replay.py")),
               HERE.parent/"belief/belief_actor.py", HERE.parent/"m0_doudizhu/dmc_legal_view.py",
               *(ROOT/"doudizhu/DMC/env"/name for name in ("env.py", "game.py", "move_generator.py", "move_detector.py",
                                                          "move_selector.py", "utils.py", "bid_heuristic.py")))
    receipt["source_sha256"] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources}
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # import/setup only; no frozen audit, weights or previous fixtures
    import common_e2e as e2e
    import common_replay as bridge
    from public_belief_maddpg import PublicBeliefAgent, ACTOR_SCHEMA, VARIANTS, TRAINING_RECIPE, DEPLOYMENT_FORMAT

    torch = native.torch
    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "cloud must use one CPU thread")
    torch.use_deterministic_algorithms(True)
    receipt["runtime"] = {"python": platform.python_version(), "numpy": native.np.__version__, "torch": str(torch.__version__),
                          "platform": platform.platform(), "cpu_threads": torch.get_num_threads(), "deterministic": True}
    receipt.update(recipe=TRAINING_RECIPE, actor_schema=ACTOR_SCHEMA, replay_schema=bridge.SCHEMA,
                   deployment_format=DEPLOYMENT_FORMAT)
    examples, selected, utility, fixture_record = fixture(native, bridge, e2e)
    receipt["new_replay_fixture"] = fixture_record
    with TemporaryDirectory(prefix="g2-public-belief-learner-", dir="/tmp") as temp:
        for variant in VARIANTS:
            agent = PublicBeliefAgent(variant, seed=INIT_SEED, shrinkage=0. if variant == "p0" else .02)
            rows = matched_rows(bridge, examples, selected, utility, variant)
            rank = agent.actor.rank_head
            before = None if rank is None else model_hash(rank)
            record = receipt["arms"][variant] = {"mixed": checked_update(native, agent, rows, UPDATE_SEED)}
            if rank is not None:
                need(model_hash(rank) != before, "mixed update did not change the residual rank head")
            record["label_rejection"] = malformed_label_guard(torch, agent, rows[0], examples[selected[0]][3])
            record["all_terminal"] = checked_update(native, agent, [rows[-1]], UPDATE_SEED+1)
            record["reload"] = reload_guard(native, e2e, bridge, agent, Path(temp), fixture_record["initial_sha256"], VARIANTS)
    for check in ("mixed", "all_terminal"):
        need(len({r[check]["actor_packet_sha256"] for r in receipt["arms"].values()}) == 1,
             "variants consumed different current or target input packets")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", required=True, choices=("codex", "grok"))
    parser.add_argument("--generated-dev-only", action="store_true", required=True)
    parser.add_argument("--output", type=Path, help="optional exclusive new receipt directly under /tmp")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("run only on a designated Linux cloud CPU")
    if args.output is not None and args.output.parent.resolve() != Path("/tmp").resolve():
        parser.error("--output must be directly under /tmp")
    receipt = {"schema": SCHEMA, "provider": args.cloud_provider, "generated_dev_only": True, "formal_training": False,
               "planned_optimizer_updates_per_arm": 2, "selected_replay_seed": TRAIN_SEED, "reload_seed": RELOAD_SEED,
               "init_seed": INIT_SEED, "update_seed_base": UPDATE_SEED, "arms": {},
               "limits": ["Generated-deal learner guard, no performance or posterior estimates.",
                          "No sealed data, old audit, previous development fixture, external checkpoint or DMC learner."]}
    try:
        run(receipt)
        receipt.update(status="PASS_PUBLIC_BELIEF_LEARNER_DEV_GUARD", script_exit_code=0)
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc(file=sys.stderr)
        receipt.update(status="FAIL_PUBLIC_BELIEF_LEARNER_DEV_GUARD", script_exit_code=1,
                       failure={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
    raw = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(raw)
    print(raw, end="", flush=True)
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
