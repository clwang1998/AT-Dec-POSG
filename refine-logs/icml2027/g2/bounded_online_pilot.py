"""One bounded 10k common32 online pilot group; approved Linux cloud CPU only."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
SCHEMA = "g2-bounded-common32-online-dev-v1"
ARMS = ("h", "p0", "dmc_a", "dmc_ab")
FAMILY = {"h": "h_family", "p0": "h_family", "dmc_a": "dmc_family", "dmc_ab": "dmc_family"}
GROUPS = (0, 1, 2)
TARGET, UPDATES, VAL_DEALS = 10_000, 153, 48
VAL_BASE = 2_711_090_000
SEED_WIDTH = 20_000
MIB = 1024*1024
RSS_CAP_MIB = 2500
EXPORT_CAP = 100 * 1024  # compressed audit sidecar; raw final JSON is separate


def need(condition, why):
    if not bool(condition):
        raise RuntimeError(why)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(encoded(value).encode("ascii")).hexdigest()


def seed_plan(group):
    result = {}
    for offset, family in enumerate(("h_family", "dmc_family")):
        i = 2*group + offset
        seed = 27_111_001 + 16*i
        result[family] = {"dealer_base": 2_711_100_000 + i*SEED_WIDTH,
                          "init_seed": seed, "torch_seed": seed+1,
                          "replay_seed": seed+2, "exploration_seed": seed+3}
    return result


def cgroup_snapshot():
    # Read-only, best effort, cgroup v2 mounted namespace root.
    result = {}
    for key in ("current", "max", "peak"):
        try:
            v = Path("/sys/fs/cgroup", f"memory.{key}").read_text().strip()
            result[key + "_bytes"] = int(v) if v.isdigit() else None
        except OSError:
            result[key + "_bytes"] = None
    return result


def mem():
    now = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                now = int(line.split()[1])*1024
                break
    except OSError:
        pass
    return {**base.memory(), "current_process_rss_bytes": now, "cgroup_v2": cgroup_snapshot()}


class Journal:
    """Compact raw JSONL in gzip; no per-row tensors, labels or checkpoints."""

    def __init__(self, handle, start, limit, rss_cap):
        self.handle, self.start, self.deadline, self.rss_cap = handle, start, start+limit, rss_cap
        self.current_arm = None
        self.total_events = 0
        self.arm_rss_high = 0
        self.sample_progress = None

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("10k development cap hit; partial arms are not comparable")

    def check_memory(self):
        facts = mem()
        current = facts["current_process_rss_bytes"] or facts["process_lifetime_peak_rss_bytes"]
        self.arm_rss_high = max(self.arm_rss_high, current)
        need(current <= self.rss_cap, "process RSS exceeded the predeclared limit")
        cg = facts["cgroup_v2"]
        if cg["current_bytes"] is not None and cg["max_bytes"] is not None:
            need(cg["current_bytes"] < .90*cg["max_bytes"], "cgroup memory reached 90% of limit")
        return facts

    def emit(self, event, **record):
        if event == "training_started_deal":
            return  # final ordered hashes and a shared prefix witness retain identity
        if event == "training_completed_deal":
            record = {"a": record["arm"], "d": record["deal_id"],
                      "t": record["through_environment_decision"], "n": record["decisions"],
                      "r": record["replay_rows"], "u": record["utility"], "adp": record["adp"]}
        if event == "validation_completed_deal":
            record = {"a": record["arm"], "d": record["deal_id"], "n": record["decisions"],
                      "u": record["utility"], "adp": record["adp"]}
        item = {"event": event, "elapsed_seconds": round(time.perf_counter()-self.start, 6), **record}
        self.handle.write(encoded(item)+"\n")
        self.total_events += 1
        if self.total_events % 48 == 0 or event in ("arm_finished", "arm_failed", "finish"):
            self.handle.flush()


class SeededFactory:
    """Reuse the native generator and fingerprint; only generated rank deals."""

    def __init__(self, registry, dealer_base, validation_keys):
        self.registry, self.dealer_base, self.validation_keys = registry, dealer_base, validation_keys
        self.keys, self.offset, self.duplicates = [], 0, 0

    def open(self, split, index):
        if split == "validation":
            deal, expected = self.validation_keys[index]
            env, found = self.registry._make(deal)
            need(expected == found, "validation initial deal changed")
            return env, deal, found
        need(split == "train" and 0 <= index <= len(self.keys), "nonsequential training deal request")
        if index < len(self.keys):
            deal, expected = self.keys[index]
            env, found = self.registry._make(deal)
            need(found == expected, "paired initial training deal changed")
            return env, deal, found
        while self.offset < SEED_WIDTH:
            deal = self.dealer_base+self.offset
            self.offset += 1
            env, found = self.registry._make(deal)
            if found in self.registry.by_fingerprint:
                self.duplicates += 1
                continue
            self.registry.by_fingerprint[found] = deal
            self.keys.append((deal, found))
            return env, deal, found
        raise RuntimeError("generated training seed span exhausted")


def validation_keys(registry):
    out = []
    for offset in range(10_000):
        deal = VAL_BASE+offset
        _, fingerprint = registry._make(deal)
        if fingerprint not in registry.by_fingerprint:
            registry.by_fingerprint[fingerprint] = deal
            out.append((deal, fingerprint))
        if len(out) == VAL_DEALS:
            return out
    raise RuntimeError("generated validation seed span exhausted")


def quantiles(values):
    if not values:
        return None
    return {key: float(x) for key, x in zip(("min", "median", "p95", "max"),
                                             np.quantile(values, (0, .5, .95, 1)))}


def trainer_class():
    class Trainer(base.Trainer):
        def __init__(self, arm, factory, journal, seeds):
            self.arm, self.factory, self.journal, self.seeds = arm, factory, journal, seeds
            self.is_dmc = arm.startswith("dmc_")
            self.cls = dmc.DmcAgent if self.is_dmc else (public.PublicBeliefAgent if arm == "p0" else v2.HAgent)
            self.agent = self.cls(arm, seed=seeds["init_seed"])
            torch.manual_seed(seeds["torch_seed"])
            self.rng = np.random.default_rng(seeds["replay_seed"])
            self.replay = base.Replay()
            self.pending = None
            self.env_steps = self.started = self.completed = self.completed_steps = 0
            self.counts, self.explored = Counter(), Counter()
            self.belief_substeps = self.sampled = 0
            self.dmc_updates_with_b_gradients = 0
            self.update_seconds = self.scoring_seconds = 0.
            self.replay_priorities = {key: base.Moment() for key in
                                      ("action_to_sample_updates", "action_to_sample_env_steps",
                                       "terminal_to_sample_env_steps")}
            self.trace, self.update_trace = sha256(), sha256()
            self.initial_model = base.model_facts(base.agent_modules(self.agent, self.is_dmc))
            self.candidate_sizes, self.replay_rows_at_updates, self.batch_tensor_bytes = [], [], []
            self.h_p0_verified_no_label_rows = 0
            self.p0_terminal_rows = 0

        def select(self, frame, episode):
            # RNG by deal/step/seat instead of a branch-consumed advancing
            # stream. A common draw does not mean two legal catalogs agree.
            n = len(frame.view.candidates)
            self.candidate_sizes.append(n)
            key = [self.seeds["exploration_seed"], episode.deal, episode.step,
                   cv.SEATS.index(frame.view.seat)]
            epsilon = np.random.default_rng([*key, 0])
            if n > 1 and epsilon.random() < base.EPSILON:
                self.explored[frame.view.seat] += 1
                return int(np.random.default_rng([*key, 1]).integers(n))
            start = time.perf_counter()
            scores = self.agent.score(frame)
            self.scoring_seconds += time.perf_counter()-start
            need(scores.shape == (n,) and np.isfinite(scores).all(), "invalid legal score")
            return int(scores.argmax())

        def update(self):
            journal = self.journal
            journal.check_time()
            journal.check_memory()
            retained = len(self.replay.items)
            need(retained >= base.BATCH_SIZE, "replay fell below the fixed full-batch floor")
            self.replay_rows_at_updates.append(retained)
            prior = self.agent.updates
            indices = self.rng.choice(retained, base.BATCH_SIZE, replace=False).tolist()
            sample = [self.replay.items[i] for i in indices]
            rows = [r[0] for r in sample]
            self.batch_tensor_bytes.append(sum(r[-1] for r in sample))
            for _, at_step, at_update, eligible, _ in sample:
                self.replay_priorities["action_to_sample_updates"].add(prior-at_update)
                self.replay_priorities["action_to_sample_env_steps"].add(self.env_steps-at_step)
                self.replay_priorities["terminal_to_sample_env_steps"].add(self.env_steps-eligible)
            if not self.is_dmc:
                need(all(row.label is None for row in rows), "H/P0 must never receive hidden rank targets")
                self.h_p0_verified_no_label_rows += len(rows)
            start = time.perf_counter()
            stats = self.agent.update(rows)
            wall = time.perf_counter()-start
            self.update_seconds += wall
            need(self.agent.updates == prior+1 and stats["rows"] == base.BATCH_SIZE,
                 "learner deviated from full scheduled update")
            self.sampled += base.BATCH_SIZE
            sample_keys = [[r.schema, r.frame.digest, r.index, i] for r, i in zip(rows, indices)]
            actual_hash = None
            if self.is_dmc:
                expected = [r.selected_input_sha256 for r in rows]
                need(expected == stats["selected_row_sha256"], "actual DMC sample provenance changed")
                actual_hash = stats["learner_input_sha256"]
                expected_hash = dmc._input_sha(np.stack([r.z for r in rows]),
                                               np.stack([r.x for r in rows]))
                need(actual_hash == expected_hash and stats["coord_loss_enabled"] == (self.arm == "dmc_ab"),
                     "DMC treatment or actual learner tensor provenance changed")
                grads = stats["head_grad_norms"]
                sg, rg = (grads[k] for k in ("coord_sender_head", "coord_receiver_head"))
                need(self.arm != "dmc_a" or sg == rg == 0., "A unexpectedly updated B heads")
                self.dmc_updates_with_b_gradients += int(sg > 0 and rg > 0)
                sample_keys = [k+[expected[j]] for j, k in enumerate(sample_keys)]
                loss = stats["loss"]
            else:
                sample_keys = [key + [r.next_frame.digest if r.next_frame is not None else None,
                                      r.terminal, r.reward] for key, r in zip(sample_keys, rows)]
                need(stats["optimizer_steps"] == {"actor_policy_adam": 1, "critic_adam": 1,
                                                  "actor_belief_adam": 0, "total": 2}
                     and stats["belief_substeps"] == 0 and stats["belief_loss"] is None,
                     "H/P0 unexpectedly ran a supervised optimizer step")
                if self.arm == "p0":
                    terminal = sum(row.terminal for row in rows)
                    need(stats["terminal_target_forward_rows"] == 0 and
                         stats["terminal_zero_continuation_rows"] == terminal and
                         stats["target_forward_rows"] + terminal == len(rows),
                         "P0 terminal/live target accounting changed")
                    self.p0_terminal_rows += terminal
                loss = stats["actor_objective_loss"]
            update_key = digest([self.arm, self.env_steps, prior+1, sample_keys, actual_hash])
            self.update_trace.update(bytes.fromhex(update_key))
            journal.sample_progress = {"arm": self.arm, "last_complete_environment_decision": self.env_steps,
                                       "learner_updates": prior+1, "retained_replay_rows": retained}
            journal.emit("u", a=self.arm, t=self.env_steps, i=prior+1, n=retained,
                         h=update_key, s=round(wall, 6), l=round(float(loss), 7))

    return Trainer


def reference_frames(factory, journal):
    """A separate in-memory launch of the first validation deal, scripted only."""
    env, _, _ = factory.open("validation", 0)
    out, step = {}, 0
    while len(out) < 2 and not env.done:
        journal.check_time()
        need(step < STEP_LIMIT, "unbounded checkpoint verification fixture")
        info = env.infoset
        seat = info.player_position
        action = scripted_landlord(info)
        if seat in cv.SEATS[1:] and seat not in out:
            out[seat] = base.actor_frame(info)
        base.step(env, seat, action, step)
        step += 1
    need(set(out) == set(cv.SEATS[1:]), "checkpoint equivalence did not exercise both farmer seats")
    return out


def arm_run(Trainer, arm, factory, seeds, journal, out, entry):
    journal.current_arm = arm
    journal.arm_rss_high = 0
    journal.sample_progress = None
    start = time.perf_counter()
    cpu_start = time.process_time()
    resource_start = journal.check_memory()
    trainer = Trainer(arm, factory, journal, seeds)
    init_time = base.elapsed(start)
    init_cpu = time.process_time()-cpu_start
    entry.update(seed_family=FAMILY[arm], initial_model=trainer.initial_model)
    journal.emit("arm_started", arm=arm, startup_seconds=init_time, rss=resource_start)
    start = time.perf_counter()
    cpu_start = time.process_time()
    while trainer.env_steps < TARGET:
        trainer.act()
        if trainer.env_steps % 128 == 0:
            journal.check_memory()
    duration = base.elapsed(start)
    train_cpu = time.process_time()-cpu_start
    journal.check_time()
    training = trainer.snapshot()
    entry["training"] = training
    need(training["environment_decisions"] == TARGET and training["learner_updates"] == UPDATES and
         training["sampled_replay_rows_with_reuse"] == UPDATES*base.BATCH_SIZE, "10k budget mismatched")
    if arm in ("h", "p0"):
        need(trainer.h_p0_verified_no_label_rows == UPDATES*base.BATCH_SIZE and
             trainer.agent.optimizer_step_counts == training["optimizer_steps"],
             "H/P0 sample or optimizer witness incomplete")
    if arm == "p0":
        need(trainer.p0_terminal_rows > 0, "P0 terminal handling was not tested")
    if trainer.is_dmc:
        # At least one A+B batch must activate both heads; the exact counts
        # are reported. A's heads must stay zero on every individual batch.
        grad_updates = training["dmc_updates_with_both_b_head_gradients"]
        need(1 <= grad_updates <= UPDATES if arm == "dmc_ab" else grad_updates == 0,
             "DMC B gradient coverage did not match its treatment")
    entry.update(training_deal_keys_sha256=digest(factory.keys[:trainer.started]),
                 ordered_update_sha256=trainer.update_trace.hexdigest(),
                 sample_provenance={"per_update_schema": "u.h is SHA-256 of arm, decision clock, "
                                    "update ordinal, ordered row keys/replay slots, and DMC learner tensor SHA",
                                    "h_p0_row_key": "schema, capture digest, candidate index, replay slot, "
                                    "next capture digest or null, terminal, reward",
                                    "dmc_row_key": "schema, capture digest, candidate index, replay slot, "
                                    "selected input SHA",
                                    "ordered_update_sha256": "SHA-256 of binary u.h digests in update order"},
                 no_hidden_rank_labels_on_sampled_rows=trainer.h_p0_verified_no_label_rows,
                 p0_sampled_terminal_rows=trainer.p0_terminal_rows if arm == "p0" else None)
    training_rss = journal.check_memory()
    sampled_training_rss = journal.arm_rss_high
    start = time.perf_counter()
    frames = reference_frames(factory, journal)
    with TemporaryDirectory(prefix=f"{arm}-pilot-deployment-", dir=out) as tmp:
        checkpoint = Path(tmp)/"generated_dev.pt"
        trainer.agent.save(checkpoint)
        deployed = trainer.cls.load(checkpoint, arm=arm)
        for frame in frames.values():
            np.testing.assert_array_equal(trainer.agent.score(frame), deployed.score(frame))
        entry["checkpoint"] = {"sha256": base.file_hash(checkpoint), "bytes": checkpoint.stat().st_size,
                               "matching_scores_for_farmer_seats": sorted(frames),
                               "development_bundle_retained": False}
    io = base.elapsed(start)
    # Do not hold two independently trained arms resident. This arm's trainer
    # and its newly reloaded deployment object coexist for validation.
    start = time.perf_counter()
    cpu_start = time.process_time()
    entry["validation"] = base.validate(deployed, factory, VAL_DEALS, journal, arm, TARGET)
    val_time = base.elapsed(start)
    val_cpu = time.process_time()-cpu_start
    entry["resources"] = {
        "startup_seconds": init_time, "training_seconds": duration,
        "startup_process_cpu_seconds": init_cpu, "training_process_cpu_seconds": train_cpu,
        "training_environment_decisions_per_second": TARGET/max(duration, 1e-9),
        "learner_updates_per_training_second": UPDATES/max(duration, 1e-9),
        "training_seconds_in_policy_score": trainer.scoring_seconds,
        "training_seconds_in_learner": trainer.update_seconds,
        "checkpoint_io_and_score_verification_seconds": io, "validation_seconds": val_time,
        "validation_process_cpu_seconds": val_cpu,
        "validation_deals_per_second": VAL_DEALS/max(val_time, 1e-9),
        "start_memory": resource_start, "training_end_memory": training_rss,
        "sampled_training_peak_process_rss_bytes": sampled_training_rss,
        **journal.check_memory(), "sampled_arm_peak_process_rss_bytes": journal.arm_rss_high,
        "candidate_counts": quantiles(trainer.candidate_sizes),
        "retained_replay_rows_at_updates": quantiles(trainer.replay_rows_at_updates),
        "sampled_batch_conservative_packed_replay_bytes": quantiles(trainer.batch_tensor_bytes),
        "train_profile_includes": "environment, packing, scoring, sampling, learner and compact journal",
        "train_profile_excludes": "model startup, deployment save/reload and validation",
    }
    entry["final_model"] = base.model_facts(base.agent_modules(trainer.agent, trainer.is_dmc))
    primary = "general_model" if trainer.is_dmc else "actor"
    need(entry["initial_model"][primary]["parameters_sha256"] !=
         entry["final_model"][primary]["parameters_sha256"], "optimizer did not change actor parameters")
    journal.emit("arm_finished", arm=arm, resources=entry["resources"], training=training,
                 update_sha256=entry["ordered_update_sha256"])
    journal.current_arm = None


def run(result, out, journal):
    global base, native, bridge, dmc, v2, public, cv, np, torch, LegalOnly, STEP_LIMIT, scripted_landlord
    root = ROOT
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    need(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "missing full source SHA")
    result["git_commit"] = commit
    sys.path.insert(0, str(G1))
    import common32_pilot as base
    import audit as native
    native.load()
    np, torch = native.np, native.torch
    import common_view as cv
    import common_replay as bridge
    import common_dmc as dmc
    import common_maddpg_v2 as v2
    import public_belief_maddpg as public
    from common_e2e import LegalOnly, STEP_LIMIT, scripted_landlord
    # Base rollout and legal projection helpers read their dependencies at
    # module scope; wire only what we use, never launch the previous pilot.
    base.native, base.np, base.torch, base.bridge, base.dmc = native, np, torch, bridge, dmc
    base.LegalOnly, base.STEP_LIMIT, base.scripted_landlord = LegalOnly, STEP_LIMIT, scripted_landlord
    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "requires single-thread CPU")
    need((base.WARMUP, base.UPDATE_INTERVAL, base.BATCH_SIZE, base.EPSILON) == (256, 64, 32, .05) and
         (base.REPLAY_ROWS, base.REPLAY_BYTES) == (512, 128*MIB), "frozen replay/update schedule drift")
    torch.use_deterministic_algorithms(True)
    result["source_sha256"] = {str(p.relative_to(root)): base.file_hash(p) for p in (
        HERE/"bounded_online_pilot.py", HERE/"common32_pilot.py", HERE/"common_maddpg_v2.py",
        HERE/"public_belief_maddpg.py", HERE/"public_belief_actor.py", G1/"audit.py",
        G1/"common_view.py", G1/"common_replay.py", G1/"common_dmc.py", G1/"common_actors.py",
        G1/"common_e2e.py", G1/"common_maddpg.py", HERE.parent/"belief"/"belief_actor.py",
        root/"doudizhu/DMC/dmc/models.py", root/"doudizhu/DMC/env/env.py", root/"doudizhu/DMC/env/game.py",
        root/"rebuttal_experiments/doudizhu/rebuttal_maddpg/agent.py",
        root/"rebuttal_experiments/doudizhu/rebuttal_maddpg/encoding.py",
        root/"rebuttal_experiments/doudizhu/rebuttal_maddpg/environment.py",
        root/"rebuttal_experiments/doudizhu/rebuttal_maddpg/networks.py",
        root/"rebuttal_experiments/doudizhu/rebuttal_maddpg/replay.py")}
    result["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": str(torch.__version__), "schema": cv.SCHEMA, "threads": 1,
                         "cuda_visible": False, "previous_arms_resident_by_design": False,
                         "rss_method": "Linux ru_maxrss is process-lifetime high-water in KiB, "
                                       "converted to bytes; proc VmRSS snapshots are per phase, "
                                       "cgroup v2 values are shared job totals, not per-arm"}
    journal.check_time()
    registry = base.DealFactory(native.Env)
    val = validation_keys(registry)
    result["validation_deal_key_sha256"] = digest(val)
    result["validation_deal_ids"] = [d for d, _ in val]
    factories = {k: SeededFactory(registry, plan["dealer_base"], val)
                 for k, plan in result["seed_plan"].items()}
    Trainer = trainer_class()
    for arm in ARMS:
        family = FAMILY[arm]
        arm_run(Trainer, arm, factories[family], result["seed_plan"][family],
                journal, out, result["arms"].setdefault(arm, {}))
        actual = [(r["deal_id"], r["initial_sha256"]) for r in result["arms"][arm]["validation"]["deals"]]
        need(actual == val, "shared validation fingerprint mismatch")
    result["training_deal_identity_check"] = {}
    for family, factory in factories.items():
        members = [s for s in ARMS if FAMILY[s] == family]
        counts = [result["arms"][s]["training"]["started_deals"] for s in members]
        n = min(counts)
        need(n > 0 and len(factory.keys) == max(counts), "training-deal audit coverage drift")
        result["training_deal_identity_check"][family] = {
            "arms": members, "complete_started_counts": dict(zip(members, counts)),
            "prefix_match": True, "common_started_prefix": n,
            "common_started_prefix_sha256": digest(factory.keys[:n]),
            "duplicate_draws_skipped": factory.duplicates}
    a, b = (result["arms"][s] for s in ("dmc_a", "dmc_ab"))
    need(a["initial_model"] == b["initial_model"] and
         a["training"]["optimizer_steps"] == b["training"]["optimizer_steps"],
         "DMC-A/A+B initialization or optimizer budget differs")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("grok", "codex"), required=True)
    parser.add_argument("--generated-dev-only", action="store_true", required=True)
    parser.add_argument("--seed-group", type=int, choices=GROUPS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="exclusive new /tmp directory")
    parser.add_argument("--walltime-seconds", type=int, default=1200)
    parser.add_argument("--rss-cap-mib", type=int, default=RSS_CAP_MIB)
    args = parser.parse_args()
    if platform.system() != "Linux" or not (1 <= args.walltime_seconds <= 1800 and
                                            256 <= args.rss_cap_mib <= RSS_CAP_MIB):
        parser.error("requires approved cloud Linux CPU and bounded resource settings")
    out = args.output
    if out.parent.resolve() != Path("/tmp").resolve() or out.name in ("", ".", ".."):
        parser.error("output must be a new directory directly under /tmp")
    out.mkdir(mode=0o700, exist_ok=False)
    start = time.perf_counter()
    result = {"schema": SCHEMA, "provider": args.cloud_provider, "seed_group": args.seed_group,
              "generated_dev_only": True, "formal_training_or_release": False, "device": "cpu",
              "target_environment_decisions": TARGET, "arms": {}, "seed_plan": seed_plan(args.seed_group),
              "schedule": {"warmup": 256, "interval": 64, "batch_size": 32, "target_updates": UPDATES,
                           "eps": .05, "validation_deals": VAL_DEALS, "validation_seed_base": VAL_BASE,
                           "walltime_seconds": args.walltime_seconds, "rss_cap_mib": args.rss_cap_mib,
                           "replay": "same chronological completed-deal 512-row/128-MiB conservative FIFO",
                           "landlord": "deterministic weak scripted legal opponent",
                           "exploration": "separate Bernoulli/rank PCG64 domain keyed by seed/deal/step/seat"},
              "scope": "development sizing/outcomes only; no formal training, checkpoint selection, "
                       "Full, adaptive landlord, old audit or external deal inputs",
              "pairing": "within family: same generated dealer prefix, network-init seed, Torch update "
                         "seed, replay seed and keyed exploration. Diverged histories/replay catalogs may "
                         "change draws; different families/groups use disjoint training seed domains. "
                         "Common 48 validation deals shared across all groups and arms."}
    journal_path = out/"journal.jsonl.gz"
    with gzip.open(journal_path, "xt", compresslevel=6, encoding="ascii") as handle:
        journal = Journal(handle, start, args.walltime_seconds, args.rss_cap_mib*MIB)
        try:
            run(result, out, journal)
            result.update(status="PASS_BOUNDED_DEV_ONLY", script_exit_code=0)
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc(file=sys.stderr)
            result.update(status="DEV_FAILED", script_exit_code=1, failed_arm=journal.current_arm,
                          last_completed_learner_update=journal.sample_progress,
                          error={"type": type(error).__name__, "message": str(error)})
            journal.emit("arm_failed", arm=journal.current_arm, error=result["error"])
        journal.emit("finish", status=result["status"], script_exit_code=result["script_exit_code"])
    raw = journal_path.read_bytes()
    result.update(elapsed_seconds=round(time.perf_counter()-start, 6),
                  journal_sha256=sha256(raw).hexdigest(), journal_compressed_bytes=len(raw),
                  journal_records=journal.total_events)
    result.update(journal_compressed_cap_bytes=EXPORT_CAP,
                  journal_within_export_cap=len(raw) <= EXPORT_CAP)
    if not result["journal_within_export_cap"] and result["script_exit_code"] == 0:
        result.update(status="DEV_FAILED", script_exit_code=1,
                      error={"type": "AuditExportCapExceeded",
                             "message": "preserved raw journal exceeds 100 KiB; receipt controls final status"})
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    tmp = out/"receipt.json.partial"
    with tmp.open("x", encoding="ascii") as handle:
        handle.write(payload)
    tmp.rename(out/"receipt.json")
    print(payload, end="", flush=True)
    return result["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
