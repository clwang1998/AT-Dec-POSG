"""Cloud CPU only: fixed-role, generated-dev acceptance of the V2 H/Belief step."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
ARMS = ("h", "belief")
TRAIN_SEEDS = (2_701_610_111, 2_701_610_112)
DEPLOY_SEED = 2_701_610_151
INIT_SEED, UPDATE_SEED = 27_016_101, 27_016_102
SCHEMA = "g2-common32-joint-actor-v2-acceptance-v1"
EXPECTED_STEPS = {"actor_policy_adam": 1, "critic_adam": 1, "actor_belief_adam": 0, "total": 2}


def need(ok, message):
    if not ok:
        raise AssertionError(message)


def canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def tensor_cpu(tensor):
    need(tensor.device.type == "cpu", "non-CPU learner input")
    return tensor.detach().numpy().copy()


def add_arrays(digest, *arrays):
    for array in arrays:
        digest.update(canonical((array.shape, array.dtype.str)).encode("ascii") + b"\0")
        digest.update(array.tobytes())


def model_hash(model):
    digest = sha256()
    for name, value in model.named_parameters():
        digest.update(name.encode("ascii") + b"\0")
        add_arrays(digest, tensor_cpu(value))
    return digest.hexdigest()


def init_deal(env_class, seed, seats):
    env = env_class(None, seed)
    raw = env.reset()
    hands = [sorted(raw.all_handcards[seat]) for seat in ("landlord", *seats)]
    hands.append(sorted(raw.three_landlord_cards))
    return env, sha256(canonical(hands).encode("ascii")).hexdigest()


def checked_step(env, action, seat, step):
    need(env.acting_position == seat and list(action) in env.infoset.legal_actions, "wrong seat or illegal move")
    done, utility = env.step(list(action))
    played = env.game.card_play_action_seq
    need(done == env.done and len(played) == step+1 and played[-1][0] == seat and
         tuple(played[-1][1]) == action, "engine ledger does not match the selected action")
    need(utility in (-1.0, 1.0) if done else utility == 0.0, "wrong terminal utility")
    return utility


def collect_replay(native, e2e, bridge):
    blocks, traces = [], []
    for seed in TRAIN_SEEDS:
        env, initial_hash = init_deal(native.Env, seed, e2e.FARMERS)
        rng = native.np.random.default_rng([seed, INIT_SEED])
        trace, counts, examples = sha256(), Counter(), []
        step = 0
        while not env.done:
            need(step < e2e.STEP_LIMIT, "generated replay deal exceeded its action bound")
            raw = env.infoset
            seat = raw.player_position
            frame = None
            if seat == "landlord":
                action = e2e.scripted_landlord(raw)
            else:
                frame = bridge.capture_decision(e2e.LegalOnly(raw))
                i = int(rng.integers(len(frame.view.candidates)))
                action = bridge.action_for(frame, i)
                friend = native.E.teammate_position(seat)
                labels = tuple(map(int, native.BEL.training_target(raw.all_handcards[friend])))
                examples.append((frame, i, bridge.critic_features(raw), labels))
            trace.update(canonical((step, seat, action, None if frame is None else frame.digest)).encode("ascii") + b"\n")
            utility = checked_step(env, action, seat, step)
            counts[seat] += 1
            step += 1
        need(all(counts[seat] > 1 for seat in e2e.FARMERS), "generated replay missed one farmer seat")
        blocks.append((examples, utility))
        traces.append({"seed": seed, "initial_sha256": initial_hash, "trajectory_sha256": trace.hexdigest(),
                       "environment_decisions": step, "decisions_by_seat": dict(counts),
                       "all_farmer_frames_collected": len(examples)})
    need(len({r["initial_sha256"] for r in traces}) == len(traces), "duplicate generated initial deal")
    return blocks, traces


def matched_batch(bridge, blocks, arm):
    rows = []
    for examples, utility in blocks:
        # Include a real successor for each seat and the terminal sentinel.
        selected = {0, 1, len(examples)//2, len(examples)-1}
        for i in sorted(selected):
            frame, action, critic, labels = examples[i]
            terminal = i+1 == len(examples)
            after, _, next_critic, _ = (None, None, None, None) if terminal else examples[i+1]
            rows.append(bridge.make_h_row(frame, action, reward=utility if terminal else 0.0,
                                          next_frame=after, critic=critic, next_critic=next_critic,
                                          label=labels if arm == "belief" else None))
    return rows


def verify_forwards(np, rows, call, *, successor):
    obs, candidates, mask = call
    need(obs.shape[0] == candidates.shape[0] == mask.shape[0] == len(rows) and
         mask.shape == candidates.shape[:2] and mask.dtype == np.bool_, "invalid collated actor tensors")
    for i, row in enumerate(rows):
        frame = row.next_frame if successor else row.frame
        if frame is None:
            need(successor and row.terminal and not obs[i].any() and mask[i, 0]
                 and mask[i].sum() == 1 and not candidates[i].any(), "terminal passed real future input")
            continue
        n = len(frame.view.candidates)
        np.testing.assert_array_equal(obs[i], frame.packed.h)
        need(mask[i, :n].all() and not mask[i, n:].any() and not candidates[i, n:].any(),
             "candidate mask does not preserve the legal catalog")
        np.testing.assert_array_equal(candidates[i, :n], frame.packed.candidates)


def verify_update(native, agent, rows, arm):
    np, torch = native.np, native.torch
    learner = agent.learner
    steps, current, next_calls, rank_grads, encoder_calls = [], [], [], [], []

    def capture(calls):
        def hook(_module, args, kwargs):
            need(len(args) == 3 and not kwargs, "noncanonical argument at actor input boundary")
            calls.append(tuple(map(tensor_cpu, args)))
        return hook

    def observe_rank(_module, _args, output):
        # Belief uses this layer twice in the update. Index 0 is the CE-only
        # forward (before the current policy call); index 1 is the policy's
        # own rank logits. Nonzero index-0 gradient tests CE's actual graph.
        index = len(rank_grads)
        rank_grads.append(None)
        def record(gradient):
            a = tensor_cpu(gradient)
            need(np.isfinite(a).all(), "nonfinite rank-head gradient")
            rank_grads[index] = float(np.linalg.norm(a.astype(np.float64)))
        output.register_hook(record)

    model_before = {"actor": model_hash(agent.actor), "critic": model_hash(learner.critic),
                    "target_actor": model_hash(learner.target_actor),
                    "target_critic": model_hash(learner.target_critic)}
    if arm == "belief":
        model_before["rank_head"] = model_hash(agent.actor.rank_head)

    def observe_encoder(_module, args, kwargs):
        need(len(args) == 1 and not kwargs, "rank encoder received unauthorized inputs")
        encoder_calls.append(tensor_cpu(args[0]))

    torch.manual_seed(UPDATE_SEED)
    with ExitStack() as scope:
        def register(handle):
            scope.callback(handle.remove)

        register(agent.actor.register_forward_pre_hook(capture(current), with_kwargs=True))
        register(learner.target_actor.register_forward_pre_hook(capture(next_calls), with_kwargs=True))
        register(learner.actor_optimizer.register_step_post_hook(lambda *_: steps.append("actor")))
        register(learner.critic_optimizer.register_step_post_hook(lambda *_: steps.append("critic")))
        if arm == "belief":
            register(agent.actor.rank_head.register_forward_hook(observe_rank))
            register(agent.actor.observation_encoder.register_forward_pre_hook(observe_encoder, with_kwargs=True))
        stats = agent.update(rows)
    need(steps == ["critic", "actor"] and agent.updates == 1, "actual optimizer hook counts were not one each")
    need(stats["optimizer_steps"] == stats["cumulative_optimizer_steps"] == EXPECTED_STEPS and
         stats["belief_substeps"] == stats["belief_loss_substeps"] == 0 and
         stats["target_actor_updates"] == stats["target_critic_updates"] == 1, "V2 counters disagree with schedule")
    need(len(current) == len(next_calls) == 1, "unexpected actor / target forward counts")
    verify_forwards(np, rows, current[0], successor=False)
    verify_forwards(np, rows, next_calls[0], successor=True)
    model_after = {"actor": model_hash(agent.actor), "critic": model_hash(learner.critic),
                   "target_actor": model_hash(learner.target_actor),
                   "target_critic": model_hash(learner.target_critic)}
    if arm == "belief":
        model_after["rank_head"] = model_hash(agent.actor.rank_head)
        need(len(rank_grads) == len(encoder_calls) == 2 and rank_grads[0] is not None
             and rank_grads[0] > 0.0, "CE did not deliver a gradient to the real rank head")
        for obs in encoder_calls:
            np.testing.assert_array_equal(obs, current[0][0])
        need(stats["belief_loss_in_actor_objective"] and stats["belief_loss"] > 0,
             "missing belief term in the joint actor objective")
        need(abs(stats["actor_objective_loss"] - stats["actor_loss"] -
                 stats["belief_coefficient"] * stats["belief_loss"]) < 1e-5,
             "reported actor objective is inconsistent with actor and CE terms")
    else:
        need(stats["belief_loss"] is None and not stats["belief_loss_in_actor_objective"] and
             stats["actor_objective_loss"] == stats["actor_loss"], "H unexpectedly has a supervised loss")
    need(all(model_after[k] != model_before[k] for k in model_after), "one or more model tensors did not update")
    digest = sha256()
    add_arrays(digest, *current[0], *next_calls[0])
    return {"actual_optimizer_post_step_calls": steps, "learner_stats": stats,
            "actual_actor_and_target_input_sha256": digest.hexdigest(),
            "exact_current_rows": len(rows), "exact_nonterminal_successor_rows": sum(not r.terminal for r in rows),
            "checked_terminal_sentinel_rows": sum(r.terminal for r in rows),
            "cross_entropy_rank_output_gradient_l2": rank_grads[0] if rank_grads else None,
            "module_parameter_sha256_before": model_before, "module_parameter_sha256_after": model_after}


def verify_deployment(native, e2e, bridge, agent, arm, directory, train_hashes):
    target = directory/f"{arm}-v2.pt"
    agent.save(target)
    reload = type(agent).load(target, arm=arm)
    need(not hasattr(reload, "learner"), "deployment unexpectedly contains training-only learner")

    # Fresh synthetic v1 checkpoint stamp and current actor tensors, never a
    # persisted historical checkpoint. It would be otherwise shape-compatible.
    legacy = directory/f"{arm}-synthetic-v1.pt"
    native.torch.save({"schema": bridge.SCHEMA, "format": "common32-actor-deployment-v1", "arm": arm,
                       "obs_dim": agent.actor.observation_encoder[0].in_features,
                       "hidden_dim": agent.hidden_dim, "actor": agent.actor.state_dict()}, legacy)
    try:
        type(agent).load(legacy, arm=arm)
    except ValueError as err:
        need("unstamped V2" in str(err), "wrong V1 fixture rejection reason")
        legacy_rejection = str(err)
    else:
        raise AssertionError("V2 loader accepted a V1 checkpoint stamp")
    env, initial_hash = init_deal(native.Env, DEPLOY_SEED, e2e.FARMERS)
    need(initial_hash not in train_hashes, "deployment deal duplicates the generated training set")
    counts, digest, t = Counter(), sha256(), 0
    while not env.done:
        need(t < e2e.STEP_LIMIT, "generated deployment exceeded its action bound")
        raw = env.infoset
        seat = raw.player_position
        if seat == "landlord":
            action = e2e.scripted_landlord(raw)
        else:
            frame = bridge.capture_decision(e2e.LegalOnly(raw))
            before = agent.score(frame)
            after = reload.score(frame)
            native.np.testing.assert_array_equal(before, after)
            add_arrays(digest, after)
            action = bridge.deploy_action(reload, frame)
            need(action == frame.view.candidates[int(before.argmax())], "deployment changed candidate selection")
            counts[seat] += 1
        checked_step(env, action, seat, t)
        t += 1
    need(all(counts[seat] for seat in e2e.FARMERS), "deployment did not cover both farmer seats")
    return {"fresh_generated_seed": DEPLOY_SEED, "initial_sha256": initial_hash,
            "checkpoint_sha256": sha256(target.read_bytes()).hexdigest(),
            "synthetic_v1_rejected": legacy_rejection, "environment_decisions": t,
            "exact_reload_scores_by_seat": dict(counts), "deployed_scores_sha256": digest.hexdigest()}


def run(receipt):
    sources = (Path(__file__).resolve(), HERE/"common_maddpg_v2.py", G1/"common_maddpg.py", G1/"common_view.py",
               G1/"common_replay.py", G1/"audit.py", G1/"common_e2e.py", HERE.parent/"belief"/"belief_actor.py",
               *(ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg"/name for name in
                 ("agent.py", "environment.py", "networks.py", "encoding.py", "replay.py")))
    receipt["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    receipt["source_sha256"] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources}
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # CPU/import setup only. No old audit or G1 run is invoked.
    import common_e2e as e2e
    import common_replay as bridge
    from common_maddpg_v2 import HAgent, TRAINING_RECIPE, DEPLOYMENT_FORMAT

    torch = native.torch
    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "CPU-only one-thread setup failed")
    torch.use_deterministic_algorithms(True)
    receipt["runtime"] = {"python": platform.python_version(), "numpy": native.np.__version__,
                          "torch": str(torch.__version__), "platform": platform.platform(),
                          "cpu_threads": torch.get_num_threads(), "cpu_only": True}
    receipt.update(actor_schema=bridge.SCHEMA, recipe=TRAINING_RECIPE, deployment_format=DEPLOYMENT_FORMAT)
    blocks, traces = collect_replay(native, e2e, bridge)
    receipt["generated_replay_deals"] = traces
    with TemporaryDirectory(prefix="g2-maddpg-v2-", dir="/tmp") as temp:
        for arm in ARMS:
            agent = HAgent(arm, seed=INIT_SEED)
            rows = matched_batch(bridge, blocks, arm)
            record = receipt["arms"][arm] = verify_update(native, agent, rows, arm)
            record["reload"] = verify_deployment(native, e2e, bridge, agent, arm, Path(temp),
                                                 {r["initial_sha256"] for r in traces})
    h, belief = [receipt["arms"][name] for name in ARMS]
    need(h["actual_actor_and_target_input_sha256"] == belief["actual_actor_and_target_input_sha256"],
         "H and Belief did not consume the same captured input tensors")
    need(h["reload"]["initial_sha256"] == belief["reload"]["initial_sha256"],
         "different deal used in deployment acceptance")


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--cloud-provider", required=True, choices=("codex", "grok"))
    ap.add_argument("--generated-dev-only", action="store_true", required=True)
    ap.add_argument("--output", type=Path, help="optional exclusive new raw JSON file directly under /tmp")
    args = ap.parse_args()
    if platform.system() != "Linux":
        ap.error("run only on the designated Linux cloud CPU")
    if args.output is not None and args.output.parent.resolve() != Path("/tmp").resolve():
        ap.error("output must be directly under /tmp")
    receipt = {"schema": SCHEMA, "provider": args.cloud_provider, "generated_dev_only": True,
               "formal_training": False, "arms": {}, "learner_updates_planned_per_arm": 1,
               "train_seeds": TRAIN_SEEDS, "deployment_seed": DEPLOY_SEED,
               "initialization_seed": INIT_SEED, "update_seed": UPDATE_SEED,
               "limits": ["One development learner update per arm; no performance estimates.",
                          "Random legal farmer actions and weak scripted landlord for replay collection.",
                          "No DMC, sealed deals, historical checkpoints, or previous audits run."]}
    try:
        run(receipt)
        receipt.update(status="PASS_MADDPG_V2_DEV_ACCEPTANCE", script_exit_code=0)
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc(file=sys.stderr)
        receipt.update(status="FAIL_MADDPG_V2_DEV_ACCEPTANCE", script_exit_code=1,
                       failure={"type": type(error).__name__, "message": str(error),
                                "traceback": traceback.format_exc()})
    raw = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(raw)
    print(raw, end="", flush=True)
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
