"""Bounded common32 G2 pilot: generated development only, approved Linux cloud CPU."""

from argparse import ArgumentParser
from collections import Counter, deque
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
ARMS = ("h", "belief", "dmc_a", "dmc_ab")
FARMERS = ("landlord_up", "landlord_down")
TIERS = {
    "smoke": (512, 1024),
    "scaling": (10_000, 30_000, 100_000),
}
SPLITS = {"train": 2_701_000_000, "validation": 2_701_200_000,
          "calibration": 2_701_400_000}
SEED_STRIDE = 200_000
INIT, TORCH_RNG, REPLAY_RNG, EXPLORE_RNG, CALIBRATION_RNG = range(27_012_001, 27_012_006)
WARMUP, UPDATE_INTERVAL, BATCH_SIZE = 256, 64, 32
REPLAY_ROWS, REPLAY_BYTES = 512, 128 * 1024 * 1024
EPSILON = 0.05
RECEIPT_SCHEMA = "g2-common32-dev-pilot-v1"


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_hash(path):
    h = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def elapsed(start):
    return round(time.perf_counter() - start, 6)


def memory():
    return {"process_lifetime_peak_rss_bytes":
            int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}


class Journal:
    def __init__(self, handle, start, walltime):
        self.handle, self.start, self.deadline = handle, start, start + walltime

    def emit(self, event, **record):
        self.handle.write(encoded({"event": event, "elapsed_seconds": elapsed(self.start),
                                   **record}) + "\n")
        self.handle.flush()

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("development time cap reached; no checkpoint is selected for release")


@dataclass
class Moment:
    n: int = 0
    total: int = 0
    maximum: int = 0

    def add(self, value):
        require(value >= 0, "negative replay lag")
        self.n += 1
        self.total += value
        self.maximum = max(self.maximum, value)

    def record(self):
        return {"n": self.n, "sum": self.total, "max": self.maximum if self.n else None,
                "mean": self.total / self.n if self.n else None}


class DealFactory:
    """No source file can supply deals; register generated partitions across arms."""

    def __init__(self, env_class):
        self.env_class = env_class
        self.by_id = {}
        self.by_fingerprint = {}
        self.duplicates_skipped = Counter()
        self.ids = {split: [] for split in SPLITS}
        self.next_offsets = Counter()

    def _make(self, deal_id):
        env = self.env_class(None, deal_id)
        info = env.reset()
        initial = [tuple(sorted(info.all_handcards[s])) for s in ("landlord", *FARMERS)]
        initial.append(tuple(sorted(info.three_landlord_cards)))
        return env, sha256(encoded(initial).encode("ascii")).hexdigest()

    def open(self, split, index):
        require(0 <= index <= len(self.ids[split]), "nonsequential generated deal request")
        if index < len(self.ids[split]):
            deal_id = self.ids[split][index]
            env, fingerprint = self._make(deal_id)
            require(fingerprint == self.by_id[deal_id], "generated deal changed across arms")
            return env, deal_id, fingerprint
        while True:
            offset = self.next_offsets[split]
            self.next_offsets[split] += 1
            require(offset < SEED_STRIDE, "generated seed space exhausted")
            deal_id = SPLITS[split] + offset
            env, fingerprint = self._make(deal_id)
            if fingerprint not in self.by_fingerprint:
                self.by_fingerprint[fingerprint] = deal_id
                self.by_id[deal_id] = fingerprint
                self.ids[split].append(deal_id)
                return env, deal_id, fingerprint
            self.duplicates_skipped[split] += 1

    def receipt(self):
        return {split: {"count": len(ids), "first_id": ids[0] if ids else None,
                        "last_id": ids[-1] if ids else None,
                        "duplicate_partitions_skipped": self.duplicates_skipped[split],
                        "id_and_deal_sha256": sha256(encoded(
                            [(i, self.by_id[i]) for i in ids]).encode("ascii")).hexdigest()}
                for split, ids in self.ids.items()}


def actor_frame(info):
    return bridge.capture_decision(LegalOnly(info))


def step(env, seat, action, before):
    require(env.acting_position == seat and list(action) in env.infoset.legal_actions,
            "refusing an illegal action or misaligned seat")
    done, utility = env.step(list(action))
    ledger = env.game.card_play_action_seq
    require(done == env.done and len(ledger) == before+1 and ledger[-1][0] == seat and
            tuple(ledger[-1][1]) == action, "engine applied a different decision")
    require(utility in (-1.0, 1.0) if done else utility == 0.0, "unexpected fixed-role reward")
    return done, utility


def decision_hash(stream, deal, t, seat, action, frame=None):
    stream.update(encoded((deal, t, seat, action, None if frame is None else frame.digest))
                  .encode("ascii") + b"\n")


def rank_truth(info):
    friend = native.E.teammate_position(info.player_position)
    return tuple(map(int, native.BEL.training_target(info.all_handcards[friend])))


def calibration_corpus(factory, n, journal):
    """Fixed independent state corpus; all seats use deterministic nonlearning policies."""
    packets, contexts, truth, seats, key_frames = [], [], [], [], {}
    trace = sha256()
    coverage = {seat: Counter() for seat in FARMERS}
    for index in range(n):
        env, deal, fingerprint = factory.open("calibration", index)
        rng = np.random.default_rng([CALIBRATION_RNG, deal])
        counts = Counter()
        t = 0
        while not env.done:
            journal.check_time()
            require(t < STEP_LIMIT, "calibration deal exceeded simulator step bound")
            info = env.infoset
            seat = info.player_position
            frame = None
            if seat == "landlord":
                action = scripted_landlord(info)
            else:
                frame = actor_frame(info)
                coverage[seat]["farmer_decisions"] += 1
                coverage[seat]["legal_candidates_total"] += len(frame.view.candidates)
                coverage[seat]["multi_candidate_decisions"] += int(len(frame.view.candidates) > 1)
                coverage[seat]["decisions_after_32_completed_actions"] += int(t > 32)
                packets.append(frame.packed.h)
                contexts.append(belief_metrics.public_context(frame.view))
                seats.append(seat)
                key_frames.setdefault(seat, frame)
                # Never passed to label_logits: truth is evaluation-only.
                truth.append(rank_truth(info))
                action = bridge.action_for(frame, int(rng.integers(len(frame.view.candidates))))
            decision_hash(trace, deal, t, seat, action, frame)
            step(env, seat, action, t)
            counts[seat] += 1
            t += 1
        journal.emit("calibration_generated_deal", deal_id=deal, initial_sha256=fingerprint,
                     decisions=dict(counts))
        for seat in FARMERS:
            coverage[seat]["deals_observed"] += int(counts[seat] > 0)
    require(set(key_frames) == set(FARMERS), "calibration corpus missed a farmer seat")
    unseen, sizes, bottom = zip(*contexts)
    result = {"h": np.stack(packets), "truth": np.asarray(truth, dtype=np.int64),
              "seats": seats, "unseen": np.asarray(unseen, dtype=np.int64),
              "sizes": np.asarray(sizes, dtype=np.int64), "bottom": np.asarray(bottom, dtype=np.int64),
              "key_frames": key_frames, "coverage_by_farmer": coverage}
    journal.emit("calibration_corpus", decisions=len(seats), trajectory_sha256=trace.hexdigest(),
                 coverage_by_farmer=coverage)
    return result, trace.hexdigest()


def evaluate_calibration(deployment, corpus, journal):
    predicted = []
    with torch.inference_mode():
        for offset in range(0, len(corpus["h"]), 128):
            journal.check_time()
            batch = torch.tensor(corpus["h"][offset:offset+128], dtype=torch.float32, device="cpu")
            # These are the actual deployed marginals, including its unseen-rank mask,
            # without a new post-hoc mask, projection, or temperature fit.
            predicted.append(deployment.actor.label_logits(batch).softmax(dim=-1).numpy())
    return belief_metrics.evaluate_belief(
        np.concatenate(predicted), corpus["truth"], corpus["seats"], corpus["unseen"],
        corpus["sizes"], corpus["bottom"], split=belief_metrics.DEV_SPLIT,
    )


@dataclass
class Captured:
    frame: object
    index: int
    train_context: object
    label: object
    action_step: int
    action_update: int


@dataclass
class Pending:
    env: object
    deal: int
    fingerprint: str
    rng: object
    step: int = 0
    examples: list = field(default_factory=list)
    trace: object = field(default_factory=sha256)


def actor_bytes(frame):
    if frame is None:
        return 0
    p = frame.packed
    return sum(x.nbytes for x in (p.h, p.candidates, p.dmc_z, p.dmc_x))


def replay_tensor_bytes(row):
    # Conservative accounting of packed arrays: shared next/current frames
    # can be double counted. Python, labels, model and transient memory are
    # not included; process RSS is measured separately.
    n = actor_bytes(row.frame)
    if hasattr(row, "z"):
        return n + row.z.nbytes + row.x.nbytes
    return n + actor_bytes(row.next_frame) + row.critic.nbytes + (
        0 if row.next_critic is None else row.next_critic.nbytes)


class Replay:
    def __init__(self):
        self.items = deque()
        self.tensor_bytes = 0
        self.evicted = self.inserted = self.peak_rows = self.peak_tensor_bytes = 0

    def append(self, row, capture, available_step):
        weight = replay_tensor_bytes(row)
        require(weight <= REPLAY_BYTES, "one replay row exceeds packed tensor memory cap")
        while len(self.items) >= REPLAY_ROWS or self.tensor_bytes + weight > REPLAY_BYTES:
            self.tensor_bytes -= self.items.popleft()[-1]
            self.evicted += 1
        self.items.append((row, capture.action_step, capture.action_update, available_step, weight))
        self.inserted += 1
        self.tensor_bytes += weight
        self.peak_rows = max(self.peak_rows, len(self.items))
        self.peak_tensor_bytes = max(self.peak_tensor_bytes, self.tensor_bytes)

    def stats(self):
        return {"currently_retained": len(self.items), "ever_inserted": self.inserted,
                "evicted": self.evicted, "currently_counted_packed_tensor_bytes": self.tensor_bytes,
                "peak_counted_packed_tensor_bytes": self.peak_tensor_bytes,
                "peak_rows": self.peak_rows}


def agent_modules(agent, is_dmc):
    if is_dmc:
        return {"general_model": agent.model}
    return {"actor": agent.actor, "critic": agent.learner.critic,
            "target_actor": agent.learner.target_actor, "target_critic": agent.learner.target_critic}


def model_facts(mods):
    details = {}
    for scope, module in mods.items():
        p_hash = sha256()
        for name, p in module.named_parameters():
            a = p.detach().numpy()
            p_hash.update(encoded((name, a.shape, a.dtype.str)).encode("ascii") + b"\0")
            p_hash.update(a.tobytes())
        details[scope] = {"total": sum(p.numel() for p in module.parameters()),
                          "requires_grad": sum(p.numel() for p in module.parameters() if p.requires_grad),
                          "parameters_sha256": p_hash.hexdigest()}
    return details


def optimizer_steps(arm, learner_updates, belief_substeps):
    if arm.startswith("dmc_"):
        return {"dmc_radam": learner_updates, "total": learner_updates}
    return {"actor_policy_adam": learner_updates, "critic_adam": learner_updates,
            "actor_belief_adam": belief_substeps, "total": learner_updates * 2 + belief_substeps}


class Trainer:
    def __init__(self, arm, factory, journal):
        self.arm, self.factory, self.journal = arm, factory, journal
        self.is_dmc = arm.startswith("dmc_")
        self.cls = dmc.DmcAgent if self.is_dmc else maddpg.HAgent
        self.agent = self.cls(arm, seed=INIT)
        torch.manual_seed(TORCH_RNG)
        self.rng = np.random.default_rng(REPLAY_RNG)
        self.replay = Replay()
        self.pending = None
        self.env_steps = self.started = self.completed = self.completed_steps = 0
        self.counts, self.explored = Counter(), Counter()
        self.belief_substeps = self.sampled = 0
        self.dmc_updates_with_b_gradients = 0
        self.update_seconds = self.scoring_seconds = 0.0
        self.replay_priorities = {key: Moment() for key in
                                  ("action_to_sample_updates", "action_to_sample_env_steps",
                                   "terminal_to_sample_env_steps")}
        self.trace = sha256()
        self.initial_model = model_facts(agent_modules(self.agent, self.is_dmc))
        self.journal.emit("training_arm_started", arm=self.arm, device="cpu",
                          initial_model=self.initial_model, **memory())

    def select(self, frame, episode):
        # Same independent exploration policy in all arms. RNG is local to a
        # generated deal, and does not consume the dealer or replay RNG.
        if len(frame.view.candidates) > 1 and episode.rng.random() < EPSILON:
            self.explored[frame.view.seat] += 1
            return int(episode.rng.integers(len(frame.view.candidates)))
        start = time.perf_counter()
        scores = self.agent.score(frame)
        self.scoring_seconds += time.perf_counter() - start
        require(scores.shape == (len(frame.view.candidates),) and np.isfinite(scores).all(),
                "nonfinite or misaligned actor scores")
        return int(scores.argmax())

    def act(self):
        self.journal.check_time()
        if self.pending is None:
            env, deal, finger = self.factory.open("train", self.started)
            self.started += 1
            self.pending = Pending(env, deal, finger, np.random.default_rng([EXPLORE_RNG, deal]))
            self.journal.emit("training_started_deal", arm=self.arm, deal_id=deal,
                              initial_sha256=finger, after_environment_decision=self.env_steps)
        ep = self.pending
        require(ep.step < STEP_LIMIT, "training deal exceeded simulator step bound")
        info = ep.env.infoset
        seat = info.player_position
        frame = None
        if seat == "landlord":
            action = scripted_landlord(info)
        else:
            frame = actor_frame(info)
            index = self.select(frame, ep)
            action = bridge.action_for(frame, index)
            context = dmc.labels(info, action) if self.is_dmc else bridge.critic_features(info)
            target = rank_truth(info) if self.arm == "belief" else None
            ep.examples.append(Captured(frame, index, context, target, self.env_steps+1, self.agent.updates))
        decision_hash(self.trace, ep.deal, ep.step, seat, action, frame)
        decision_hash(ep.trace, ep.deal, ep.step, seat, action, frame)
        done, utility = step(ep.env, seat, action, ep.step)
        ep.step += 1
        self.env_steps += 1
        self.counts[seat] += 1
        if done:
            self.finish_deal(utility)
        if self.env_steps >= WARMUP and (self.env_steps-WARMUP) % UPDATE_INTERVAL == 0:
            self.update()

    def finish_deal(self, utility):
        ep = self.pending
        for i, example in enumerate(ep.examples):
            if self.is_dmc:
                row = bridge.make_dmc_row(example.frame, example.index, utility=utility,
                                          labels=example.train_context)
            else:
                after = i+1 < len(ep.examples)
                nxt = ep.examples[i+1] if after else None
                row = bridge.make_h_row(
                    example.frame, example.index, reward=0.0 if after else utility,
                    next_frame=nxt.frame if after else None, critic=example.train_context,
                    next_critic=nxt.train_context if after else None, label=example.label,
                )
            self.replay.append(row, example, self.env_steps)
        self.completed += 1
        self.completed_steps += ep.step
        self.journal.emit("training_completed_deal", arm=self.arm, deal_id=ep.deal,
                          initial_sha256=ep.fingerprint, trajectory_sha256=ep.trace.hexdigest(),
                          through_environment_decision=self.env_steps, decisions=ep.step,
                          replay_rows=len(ep.examples), utility=utility, adp=ep.env.farmer_adp_score)
        self.pending = None

    def update(self):
        self.journal.check_time()
        require(len(self.replay.items) >= BATCH_SIZE,
                "not enough completed-deal replay for fixed update clock; preserve as failure")
        prior = self.agent.updates
        sample = [self.replay.items[int(i)] for i in
                  self.rng.choice(len(self.replay.items), BATCH_SIZE, replace=False)]
        for _, at_step, at_update, eligible, _ in sample:
            self.replay_priorities["action_to_sample_updates"].add(prior-at_update)
            self.replay_priorities["action_to_sample_env_steps"].add(self.env_steps-at_step)
            self.replay_priorities["terminal_to_sample_env_steps"].add(self.env_steps-eligible)
        start = time.perf_counter()
        stats = self.agent.update([entry[0] for entry in sample])
        wall = time.perf_counter()-start
        self.update_seconds += wall
        require(self.agent.updates == prior+1 and stats["rows"] == BATCH_SIZE,
                "learner did not perform the scheduled full update")
        self.sampled += BATCH_SIZE
        self.belief_substeps += int(stats.get("belief_substeps", 0))
        if self.is_dmc:
            require(stats["coord_loss_enabled"] == (self.arm == "dmc_ab"),
                    "DMC comparison no longer isolates the B treatment")
            grads = stats["head_grad_norms"]
            if self.arm == "dmc_a":
                require(grads["coord_sender_head"] == grads["coord_receiver_head"] == 0,
                        "A unexpectedly updated one or more B heads")
            self.dmc_updates_with_b_gradients += int(
                grads["coord_sender_head"] > 0 and grads["coord_receiver_head"] > 0)
            stats["selected_rows_sha256"] = sha256(
                encoded(stats.pop("selected_row_sha256")).encode("ascii")).hexdigest()
        self.journal.emit("learner_update", arm=self.arm, update=self.agent.updates,
                          through_environment_decision=self.env_steps,
                          learner_seconds=wall, metrics=stats)

    def snapshot(self):
        pending = self.pending
        finished_rows = self.replay.inserted
        pending_rows = len(pending.examples) if pending else 0
        pending_steps = pending.step if pending else 0
        require(sum(self.counts.values()) == self.env_steps == self.completed_steps + pending_steps,
                "environment budget accounting mismatch")
        require(sum(self.counts[s] for s in FARMERS) == pending_rows + finished_rows,
                "training exposure is not exhaustively accounted for")
        require(self.started == self.completed + int(pending is not None), "deal accounting mismatch")
        expected_updates = 1 + (self.env_steps-WARMUP)//UPDATE_INTERVAL
        require(self.agent.updates == expected_updates and self.sampled == BATCH_SIZE*expected_updates,
                "matched learner budget differs from scheduled count")
        require(self.belief_substeps == (expected_updates if self.arm == "belief" else 0),
                "belief supervised optimizer-step accounting changed")
        if self.arm == "dmc_ab":
            require(self.dmc_updates_with_b_gradients > 0,
                    "A+B never produced gradients in both coordination heads")
        return {
            "environment_decisions": self.env_steps, "decisions_by_seat": dict(self.counts),
            "exploration_random_draws_by_farmer": dict(self.explored),
            "started_deals": self.started, "completed_deals": self.completed,
            "completed_deal_environment_decisions": self.completed_steps,
            "pending_deal_id": pending.deal if pending else None, "pending_environment_decisions": pending_steps,
            "pending_unsampled_farmer_rows": pending_rows, "learner_updates": self.agent.updates,
            "optimizer_steps": optimizer_steps(self.arm, self.agent.updates, self.belief_substeps),
            "dmc_updates_with_both_b_head_gradients": self.dmc_updates_with_b_gradients if self.is_dmc else None,
            "sampled_replay_rows_with_reuse": self.sampled, "replay": self.replay.stats(),
            "sample_replay_lag": {k: m.record() for k, m in self.replay_priorities.items()},
            "cumulative_training_inference_seconds": self.scoring_seconds,
            "cumulative_learner_update_seconds": self.update_seconds,
            "training_trajectory_sha256": self.trace.hexdigest(),
        }


def validate(deployment, factory, count, journal, arm, target):
    total_counts = Counter()
    results = []
    trace = sha256()
    for i in range(count):
        env, deal, finger = factory.open("validation", i)
        per_deal = Counter()
        utility = 0.0
        t = 0
        while not env.done:
            journal.check_time()
            require(t < STEP_LIMIT, "validation deal exceeded simulator step bound")
            info = env.infoset
            seat = info.player_position
            frame = actor_frame(info) if seat in FARMERS else None
            action = (bridge.deploy_action(deployment, frame) if frame is not None else
                      scripted_landlord(info))
            decision_hash(trace, deal, t, seat, action, frame)
            _, utility = step(env, seat, action, t)
            total_counts[seat] += 1
            per_deal[seat] += 1
            t += 1
        result = {"deal_id": deal, "initial_sha256": finger, "decisions": t,
                  "decisions_by_seat": dict(per_deal), "utility": utility, "adp": env.farmer_adp_score}
        results.append(result)
        journal.emit("validation_completed_deal", arm=arm, target=target, **result)
    require(all(total_counts[s] for s in FARMERS), "validation missed a farmer seat")
    return {"deals": results, "farmer_wp": sum(r["utility"] > 0 for r in results)/len(results),
            "farmer_adp": sum(r["adp"] for r in results)/len(results),
            "environment_decisions": sum(total_counts.values()), "decisions_by_seat": dict(total_counts),
            "trajectory_sha256": trace.hexdigest()}


def arm_run(arm, tiers, output, factory, corpus, calibration_hash, journal, val_count, records):
    trainer = Trainer(arm, factory, journal)
    for target in tiers:
        journal.emit("tier_started", arm=arm, target=target, at_environment_decision=trainer.env_steps)
        start = time.perf_counter()
        before = trainer.env_steps
        before_updates = trainer.agent.updates
        while trainer.env_steps < target:
            trainer.act()
        train_seconds = elapsed(start)
        require(trainer.env_steps == target, "checkpoint exceeded matched exposure budget")
        training = trainer.snapshot()
        training.update({"tier_training_seconds": train_seconds,
                         "tier_environment_decisions_per_second":
                             (target-before)/max(train_seconds, 1e-9),
                         "tier_learner_updates_per_training_second":
                             (trainer.agent.updates-before_updates)/max(train_seconds, 1e-9)})
        journal.emit("tier_training_stopped", arm=arm, target=target, training=training, **memory())
        journal.check_time()
        start = time.perf_counter()
        checkpoint = output / f"{arm}-{target}-development.pt"
        trainer.agent.save(checkpoint)
        deployment = trainer.cls.load(checkpoint, arm=arm)
        for frame in corpus["key_frames"].values():
            np.testing.assert_array_equal(trainer.agent.score(frame), deployment.score(frame))
        identity = {"name": checkpoint.name, "sha256": file_hash(checkpoint),
                    "bytes": checkpoint.stat().st_size, "save_reload_and_hash_seconds": elapsed(start),
                    "equal_deployed_scores_by_farmer_seat": sorted(corpus["key_frames"]),
                    "resume_supported_by_pilot": False}
        journal.emit("checkpoint_saved_and_reloaded", arm=arm, target=target, checkpoint=identity, **memory())
        start = time.perf_counter()
        validation = validate(deployment, factory, val_count, journal, arm, target)
        validation["seconds"] = elapsed(start)
        validation["deals_per_second"] = val_count/max(validation["seconds"], 1e-9)
        validation["environment_decisions_per_second"] = (
            validation["environment_decisions"]/max(validation["seconds"], 1e-9))
        calibration = None
        if arm == "belief":
            start = time.perf_counter()
            calibration = evaluate_calibration(deployment, corpus, journal)
            calibration["corpus_trajectory_sha256"] = calibration_hash
            calibration["corpus_coverage_by_farmer"] = corpus["coverage_by_farmer"]
            calibration["seconds"] = elapsed(start)
        record = {"target_environment_decisions": target, "training": training,
                  "checkpoint": identity, "validation": validation, "calibration": calibration,
                  "initial_model": trainer.initial_model,
                  "model": model_facts(agent_modules(trainer.agent, trainer.is_dmc)), **memory()}
        journal.emit("tier_completed", arm=arm, **record)
        records.append(record)
        del deployment


def source_manifest():
    sources = (HERE/"common32_pilot.py", HERE/"belief_metrics.py", G1/"audit.py", G1/"common_view.py",
               G1/"common_actors.py", G1/"common_replay.py", G1/"common_e2e.py",
               G1/"common_maddpg.py", G1/"common_dmc.py", HERE.parent/"belief"/"belief_actor.py")
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sources}


def run(args, output, journal, receipt):
    global bridge, dmc, maddpg, np, torch, native, LegalOnly, scripted_landlord
    global STEP_LIMIT, belief_metrics
    require(platform.system() == "Linux", "run only on the approved Linux cloud CPU")
    receipt["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    receipt["source_sha256"] = source_manifest()
    # The helper only configures/imports the fixed role environment and leaf
    # adapters; do not invoke audit.run(), a legacy witness, or the G1 e2e.
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()
    np, torch = native.np, native.torch
    import common_replay as bridge
    import common_dmc as dmc
    import common_maddpg as maddpg
    from common_e2e import LegalOnly, STEP_LIMIT, scripted_landlord
    import belief_metrics

    require(not torch.cuda.is_available() and torch.get_num_threads() == 1,
            "CPU-only single-thread setup was not established")
    torch.use_deterministic_algorithms(True)
    receipt["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                          "torch": str(torch.__version__), "platform": platform.platform(),
                          "torch_cpu_threads": torch.get_num_threads(), "cpu_only": True,
                          "deterministic_torch": torch.are_deterministic_algorithms_enabled()}
    receipt["actor_schema"] = bridge.SCHEMA
    factory = DealFactory(native.Env)
    # Reserve independent validation deals before creating any training deal.
    for i in range(args.validation_deals):
        _, deal, fingerprint = factory.open("validation", i)
        journal.emit("validation_reserved_deal", deal_id=deal, initial_sha256=fingerprint)
    corpus, calibration_hash = calibration_corpus(factory, args.calibration_deals, journal)
    receipt["calibration_corpus_trajectory_sha256"] = calibration_hash
    for arm in ARMS:
        records = receipt["arms"][arm] = []
        arm_run(arm, TIERS[args.tier], output, factory, corpus, calibration_hash, journal,
                args.validation_deals, records)
    for i, target in enumerate(TIERS[args.tier]):
        expected = [(x["deal_id"], x["initial_sha256"])
                    for x in receipt["arms"][ARMS[0]][i]["validation"]["deals"]]
        for arm in ARMS:
            record = receipt["arms"][arm][i]
            require(record["training"]["environment_decisions"] == target and
                    [(x["deal_id"], x["initial_sha256"]) for x in record["validation"]["deals"]] == expected,
                    "arms did not have matched exposure and shared validation deal identities")
        a, ab = (receipt["arms"][arm][i] for arm in ("dmc_a", "dmc_ab"))
        require(a["initial_model"] == ab["initial_model"],
                "DMC A and A+B did not start from identical model parameters")
        require(a["training"]["optimizer_steps"] == ab["training"]["optimizer_steps"] and
                a["training"]["sampled_replay_rows_with_reuse"] ==
                ab["training"]["sampled_replay_rows_with_reuse"],
                "DMC A and A+B optimizer schedules diverged")
    receipt["generated_deals"] = factory.receipt()


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--cloud-provider", choices=("codex", "grok"), required=True)
    ap.add_argument("--tier", choices=tuple(TIERS), default="smoke")
    ap.add_argument("--validation-deals", type=int, default=8)
    ap.add_argument("--calibration-deals", type=int, default=8)
    ap.add_argument("--walltime-seconds", type=int)
    ap.add_argument("--output", type=Path, required=True,
                    help="exclusive new directory directly under /tmp")
    ap.add_argument("--generated-dev-only", action="store_true", required=True)
    args = ap.parse_args()
    if platform.system() != "Linux":
        ap.error("only the approved Linux cloud CPU is supported")
    if not (2 <= args.validation_deals <= 64 and 2 <= args.calibration_deals <= 64):
        ap.error("development validation and calibration each require 2..64 deals")
    if args.walltime_seconds is None:
        args.walltime_seconds = 1800 if args.tier == "smoke" else 28_800
    if not 1 <= args.walltime_seconds <= 28_800:
        ap.error("walltime must be between 1 second and 8 hours")
    output = args.output
    if output.parent.resolve() != Path("/tmp").resolve() or output.name in ("", ".", ".."):
        ap.error("output must be a new directory directly under /tmp")
    output.mkdir(mode=0o700, exist_ok=False)
    start = time.perf_counter()
    receipt = {
        "schema": RECEIPT_SCHEMA, "provider": args.cloud_provider, "tier": args.tier,
        "generated_dev_only": True, "formal_training_or_release": False, "arms": {},
        "plan": {"active_arms": ARMS, "environment_decision_targets_per_arm": TIERS[args.tier],
                 "validation_deals": args.validation_deals, "calibration_deals": args.calibration_deals,
                 "walltime_seconds": args.walltime_seconds, "train_checkpoints_selected": False,
                 "seed_split_bases": SPLITS, "init_seed": INIT, "torch_learner_seed": TORCH_RNG,
                 "replay_seed": REPLAY_RNG, "exploration_seed_domain": EXPLORE_RNG,
                 "calibration_seed_domain": CALIBRATION_RNG, "training_uniform_exploration": EPSILON,
                 "warmup_env_decisions": WARMUP, "update_interval_env_decisions": UPDATE_INTERVAL,
                 "batch": BATCH_SIZE, "replay_row_cap": REPLAY_ROWS, "replay_packed_byte_cap": REPLAY_BYTES,
                 "opponent": "same deterministic weak scripted landlord; prefers legal pass; else shortest and lexicographic",
                 "continuation": "pause exact boundary; carry pending deal into next tier; leave final tail untrained",
                 "replay": "completed deals only, bounded FIFO, uniform no replacement within each batch"},
        "boundaries": [
            "This is a development throughput, calibration, accounting and checkpoint check, not evidence of efficacy.",
            "Same three-seat action budget, initial dev decks and update clock do not imply same histories, "
            "farmer transition counts, optimizer substeps, or wall-clock cost.",
            "DMC is the audited common32 synchronous fixed-role path, not legacy asynchronous PER, Full or C.",
            "Weak scripted opponent, no bidding, no learned landlord response, no old audit or external inputs.",
            "Process peak RSS is cumulative across arms; checkpoints are dev-only and the pilot has no resume path.",
            "Two smoke checkpoints cannot establish scaling; none of these artifacts are test or paper evidence.",
        ],
    }
    with (output/"progress.jsonl").open("x", encoding="utf-8") as handle:
        journal = Journal(handle, start, args.walltime_seconds)
        journal.emit("run_started", config=receipt["plan"], provider=args.cloud_provider, tier=args.tier)
        try:
            run(args, output, journal, receipt)
            receipt.update(status="PASS_DEV_PILOT", script_exit_code=0)
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc(file=sys.stderr)
            receipt.update(status="DEV_PILOT_FAILED", script_exit_code=1, failure={
                "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        receipt.update(elapsed_seconds=elapsed(start), **memory())
        journal.emit("run_finished", status=receipt["status"], script_exit_code=receipt["script_exit_code"])
    receipt["progress_jsonl_sha256"] = file_hash(output/"progress.jsonl")
    payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with (output/"receipt.json.partial").open("x", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    (output/"receipt.json.partial").rename(output/"receipt.json")
    print(payload, end="", flush=True)
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
