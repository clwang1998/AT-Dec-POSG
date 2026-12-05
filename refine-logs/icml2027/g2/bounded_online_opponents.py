"""Opt-in paired DMC-A/A+B under a fixed public-shedding development opponent.

New independent protocol; never imports the old online entry point or rewires
any imported runner. No schedule, cloud launch, learned opponent or E3 by default.
"""

from argparse import ArgumentParser
from collections import Counter
from copy import copy
from dataclasses import dataclass, field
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
SCHEMA = "g2-public-shedding-paired-dmc-dev-v1"
OPPONENT = "public-shedding-v1"
ARMS = ("dmc_a", "dmc_ab")
SEATS = ("landlord", "landlord_up", "landlord_down")
TRAIN_BASE, VALIDATION_BASE = 2_713_100_000, 2_713_200_000
INIT, TORCH_SEED, REPLAY_SEED, EXPLORE_SEED = range(27_131_001, 27_131_005)
MIB = 1024**2
LANDLORD_FIELDS = ("player_position", "player_hand_cards", "three_landlord_cards",
                   "played_cards", "card_play_action_seq", "legal_actions")


def need(ok, why):
    if not bool(ok):
        raise RuntimeError(why)


def encoded(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(row):
    return sha256(encoded(row).encode("ascii")).hexdigest()


class Guard:
    def __init__(self, log, limit, rss):
        self.log, self.rss = log, rss
        self.start = time.perf_counter()
        self.limit = self.start+limit
        self.seq = 0

    def check(self, memory=False):
        if time.perf_counter() >= self.limit:
            raise TimeoutError("opponent-specific development wall limit")
        if memory:
            need(base.memory()["process_lifetime_peak_rss_bytes"] <= self.rss,
                 "opponent-specific development RSS high-water cap")
            try:
                current = Path("/sys/fs/cgroup/memory.current").read_text().strip()
                cap = Path("/sys/fs/cgroup/memory.max").read_text().strip()
            except OSError:
                return
            if current.isdigit() and cap.isdigit():
                need(int(current) < .90*int(cap), "cgroup memory reached 90% of limit")

    def event(self, name, **data):
        self.log.write(encoded({"event": name, "t": time.perf_counter()-self.start, **data})+"\n")
        self.seq += 1
        if self.seq % 32 == 0 or name in ("arm_finished", "failure", "finish"):
            self.log.flush()


class DealFactory:
    def __init__(self, runtime):
        self.runtime = runtime
        self.keys = {"train": [], "validation": []}
        self.used = set()
        self.offset = Counter()
        self.skipped = Counter()

    def instantiate(self, seed):
        env = self.runtime.Env(None, seed)
        info = env.reset()
        partition = [tuple(sorted(info.all_handcards[s])) for s in SEATS]
        partition.append(tuple(sorted(info.three_landlord_cards)))
        return env, digest(partition)

    def open(self, split, i):
        keys = self.keys[split]
        need(0 <= i <= len(keys), "nonsequential generated deal request")
        if i < len(keys):
            deal, expected = keys[i]
            env, actual = self.instantiate(deal)
            need(expected == actual, "shared deal fingerprint mismatch")
            return env, deal, actual
        while self.offset[split] < 20_000:
            seed = (TRAIN_BASE if split == "train" else VALIDATION_BASE)+self.offset[split]
            self.offset[split] += 1
            env, h = self.instantiate(seed)
            if h not in self.used:
                self.used.add(h)
                keys.append((seed, h))
                return env, seed, h
            self.skipped[split] += 1
        raise RuntimeError("generated deal namespace exhausted")


def compatible_farmer_swap(info):
    hands = info.all_handcards
    left, right = (list(hands[s]) for s in SEATS[1:])
    for u in left:
        for v in right:
            if u != v:
                alternate = copy(info)
                left.remove(u)
                left.append(v)
                right.remove(v)
                right.append(u)
                alternate.all_handcards = {**hands, SEATS[1]: sorted(left), SEATS[2]: sorted(right)}
                return alternate
    return None


class LandlordProxy:
    __slots__ = ("_legal",)

    def __init__(self, info):
        self._legal = {name: getattr(info, name) for name in LANDLORD_FIELDS}

    def __getattr__(self, name):
        if name not in LANDLORD_FIELDS:
            raise AssertionError(f"landlord attempted off-protocol observation: {name}")
        return self._legal[name]


class Opponent:
    """One immutable-policy adapter used at every landlord decision."""

    def __init__(self):
        self.moves = Counter()
        self.swaps = Counter()
        need(tuple(landlord.PUBLIC_FIELDS) == LANDLORD_FIELDS,
             "landlord's required projection and proxy field schema disagree")

    def act(self, info, phase, arm):
        legal = LandlordProxy(info)
        try:
            legal.all_handcards
        except AssertionError:
            pass
        else:
            raise AssertionError("landlord allowlist unexpectedly exposes private farmer hands")
        packet = landlord.view_from_infoset(legal)
        action = landlord.choose_landlord(OPPONENT, packet)
        need(action in packet.candidates and list(action) in info.legal_actions,
             "landlord returned an action outside the referee's named legal catalog")
        key = (arm, phase)
        self.moves[key] += 1
        # Predeclared first compatible landmark in each phase, not selected on results.
        if self.swaps[key] == 0:
            alternative = compatible_farmer_swap(info)
            if alternative is not None:
                need(alternative.all_handcards[SEATS[1]] != info.all_handcards[SEATS[1]],
                     "private swap failed to change farmer rank allocation")
                legal2 = landlord.view_from_infoset(LandlordProxy(alternative))
                need(legal2 == packet and landlord.choose_landlord(OPPONENT, legal2) == action,
                     "compatible private farmer swap changed landlord input or action")
                self.swaps[key] += 1
        return action

    def receipt(self, arm):
        return {phase: {"verified_legal_actions": self.moves[arm, phase],
                        "compatible_private_swap_checks": self.swaps[arm, phase]}
                for phase in ("training", "validation", "reload_fixture")}


@dataclass
class Episode:
    env: object
    seed: int
    fingerprint: str
    step: int = 0
    samples: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    trace: object = field(default_factory=sha256)


def advance(ep, opponent, model, arm, phase, *, training_clock=None, fixture_frames=None):
    """Single action boundary: training, round-trip fixture, and validation."""
    need(ep.step < STEP_LIMIT, "unbounded generated episode")
    info = ep.env.infoset
    seat = info.player_position
    need(seat == ep.env.acting_position, "referee seat drift")
    frame = None
    if seat == "landlord":
        action = opponent.act(info, phase, arm)
    else:
        frame = bridge.capture_decision(LegalOnly(info))
        if fixture_frames is not None:
            fixture_frames.setdefault(seat, frame)
        if training_clock is not None:
            bridge.verify_decision(frame)
            k = [EXPLORE_SEED, ep.seed, ep.step, SEATS.index(seat)]
            n = len(frame.view.candidates)
            if n > 1 and np.random.default_rng([*k, 0]).random() < base.EPSILON:
                index = int(np.random.default_rng([*k, 1]).integers(n))
            else:
                scores = model.score(frame)
                need(scores.shape == (n,) and np.isfinite(scores).all(), "invalid common32 scores")
                index = int(scores.argmax())
            action = bridge.action_for(frame, index)
            ep.samples.append((frame, index, dmc.labels(info, action),
                               base.Captured(frame, index, None, None, *training_clock)))
        else:
            action = bridge.deploy_action(model, frame)
    need(list(action) in info.legal_actions, "refusing nonreferee action")
    done, utility = ep.env.step(list(action))
    ep.step += 1
    ep.counts[seat] += 1
    ledger = ep.env.game.card_play_action_seq
    need(len(ledger) == ep.step and ledger[-1][0] == seat and tuple(ledger[-1][1]) == action
         and done == ep.env.done, "referee applied a different action")
    need(utility in (-1., 1.) if done else utility == 0., "unexpected action utility")
    base.decision_hash(ep.trace, ep.seed, ep.step-1, seat, action, frame)
    return done, utility


def open_episode(factory, split, i):
    env, seed, key = factory.open(split, i)
    return Episode(env, seed, key)


def finish(ep, utility):
    return {"deal_id": ep.seed, "initial_sha256": ep.fingerprint,
            "environment_decisions": ep.step, "decisions_by_seat": dict(ep.counts),
            "utility": utility, "adp": ep.env.farmer_adp_score,
            "trajectory_sha256": ep.trace.hexdigest()}


def arm_run(arm, args, factory, opponent, guard, out, record):
    guard.check(memory=True)
    torch.manual_seed(TORCH_SEED)
    model = dmc.DmcAgent(arm, seed=INIT)
    replay = base.Replay()
    rng = np.random.default_rng(REPLAY_SEED)
    initial = base.model_facts({"general_model": model.model})
    record["initial_model"] = initial
    ep, started, done_steps, active_b = None, 0, 0, 0
    n, rows_sampled = 0, 0
    update_trace = sha256()
    start, cpu = time.perf_counter(), time.process_time()
    for n in range(1, args.env_decisions+1):
        guard.check()
        if ep is None:
            ep = open_episode(factory, "train", started)
            started += 1
        done, utility = advance(ep, opponent, model, arm, "training",
                                training_clock=(n, model.updates))
        if done:
            for frame, index, label, clock in ep.samples:
                row = bridge.make_dmc_row(frame, index, utility=utility, labels=label)
                replay.append(row, clock, n)
            done_steps += ep.step
            guard.event("train_deal", arm=arm, n=n, **finish(ep, utility))
            ep = None
        if n >= base.WARMUP and (n-base.WARMUP) % base.UPDATE_INTERVAL == 0:
            guard.check(memory=True)
            retained = len(replay.items)
            need(retained >= base.BATCH_SIZE, "fewer completed replay rows than fixed batch")
            index = rng.choice(retained, base.BATCH_SIZE, replace=False).tolist()
            sample = [replay.items[i][0] for i in index]
            before = model.updates
            stats = model.update(sample)
            confirmed = [r.selected_input_sha256 for r in sample]
            tensor = dmc._input_sha(np.stack([r.z for r in sample]), np.stack([r.x for r in sample]))
            need(stats["learner_input_sha256"] == tensor and confirmed == stats["selected_row_sha256"]
                 and model.updates == before+1 and stats["rows"] == base.BATCH_SIZE,
                 "learner replay inputs changed")
            sg, rg = (stats["head_grad_norms"][key] for key in ("coord_sender_head", "coord_receiver_head"))
            need(stats["coord_loss_enabled"] == (arm == "dmc_ab")
                 and (arm != "dmc_a" or sg == rg == 0.), "B treatment changed")
            active_b += int(sg > 0 and rg > 0)
            tick = digest([n, index, confirmed, tensor])
            update_trace.update(bytes.fromhex(tick))
            guard.event("u", arm=arm, n=n, i=model.updates, sha=tick, retained=retained)
            rows_sampled += len(sample)
            record["last_completed_update"] = {"i": model.updates, "environment_decisions": n}
    wall, cpu_time = time.perf_counter()-start, time.process_time()-cpu
    guard.check(memory=True)
    expected = 1 + (args.env_decisions-base.WARMUP)//base.UPDATE_INTERVAL
    need(n == args.env_decisions and model.updates == expected and rows_sampled == expected*base.BATCH_SIZE
         and (active_b > 0 if arm == "dmc_ab" else active_b == 0),
         "unequal budgets or missing B gradients")
    record["training"] = {"environment_decisions": n, "started_deals": started,
                          "completed_deal_environment_decisions": done_steps,
                          "pending_environment_decisions": 0 if ep is None else ep.step,
                          "pending_unsampled_rows": 0 if ep is None else len(ep.samples),
                          "learner_updates": model.updates, "radam_steps": model.updates,
                          "sampled_replay_rows": rows_sampled, "ordered_update_sha256": update_trace.hexdigest(),
                          "training_deal_key_sha256": digest(factory.keys["train"][:started]),
                          "replay": replay.stats(), "updates_with_both_b_gradients": active_b,
                          "wall_seconds": wall, "process_cpu_seconds": cpu_time,
                          "process_lifetime_peak_rss_bytes": base.memory()["process_lifetime_peak_rss_bytes"]}
    need(done_steps+record["training"]["pending_environment_decisions"] == n, "unaligned pending-deal clock")
    record["trained_model"] = base.model_facts({"general_model": model.model})
    need(record["trained_model"] != initial, "no parameter update")
    with TemporaryDirectory(prefix=f"{arm}-opponent-dev-", dir=out) as scratch:
        ckpt = Path(scratch)/"deployment.pt"
        model.save(ckpt)
        reloaded = dmc.DmcAgent.load(ckpt, arm=arm)
        frames = {}
        fixture = open_episode(factory, "validation", 0)
        while len(frames) < 2 and not fixture.env.done:
            guard.check()
            advance(fixture, opponent, reloaded, arm, "reload_fixture", fixture_frames=frames)
        need(set(frames) == set(SEATS[1:]), "round-trip did not reach both farmer seats")
        for fr in frames.values():
            np.testing.assert_array_equal(model.score(fr), reloaded.score(fr))
        record["checkpoint"] = {"sha256": base.file_hash(ckpt), "bytes": ckpt.stat().st_size,
                                "both_farmer_scores_exact": True, "retained": False}
    raw, start = [], time.perf_counter()
    for i in range(args.validation_deals):
        ep = open_episode(factory, "validation", i)
        while not ep.env.done:
            guard.check()
            _, utility = advance(ep, opponent, reloaded, arm, "validation")
        raw.append(finish(ep, utility))
        guard.event("validation_deal", arm=arm, **raw[-1])
    record["validation"] = {"deals": raw, "seconds": time.perf_counter()-start,
                            "farmer_wp": sum(row["utility"] > 0 for row in raw)/len(raw),
                            "farmer_adp": sum(row["adp"] for row in raw)/len(raw)}
    record["opponent_observation_checks"] = checks = opponent.receipt(arm)
    need(all(checks[phase]["compatible_private_swap_checks"] > 0 and
             checks[phase]["verified_legal_actions"] > 0
             for phase in ("training", "validation", "reload_fixture")),
         "opponent private-swap and legality coverage insufficient")
    guard.event("arm_finished", arm=arm, training=record["training"])


def run(args, receipt, out, guard):
    global base, dmc, bridge, landlord, np, torch, LegalOnly, STEP_LIMIT
    expect = args.opponent_source_sha256
    source = HERE/"development_landlords.py"
    need(sha256(source.read_bytes()).hexdigest() == expect, "reviewed landlord source hash mismatch")
    receipt["opponent_source_sha256"] = expect
    receipt["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    need(hexsha(receipt["git_commit"], 40), "missing full source commit")
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # import setup only; never invoke its audit
    np, torch = native.np, native.torch
    import common32_pilot as base
    import common_replay as bridge
    import common_dmc as dmc
    import development_landlords as landlord
    from common_e2e import LegalOnly, STEP_LIMIT
    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "requires single-thread CPU")
    need((base.WARMUP, base.UPDATE_INTERVAL, base.BATCH_SIZE, base.REPLAY_ROWS,
          base.REPLAY_BYTES, base.EPSILON) == (256, 64, 32, 512, 128*MIB, .05),
         "audited replay or update constants drifted")
    torch.use_deterministic_algorithms(True)
    receipt["opponent_view_schema"] = landlord.SCHEMA
    receipt["replay_schema"] = bridge.SCHEMA
    receipt["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                          "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads()}
    receipt["source_sha256"] = {str(path.relative_to(ROOT)): base.file_hash(path) for path in (
        HERE/"bounded_online_opponents.py", source, HERE/"common32_pilot.py",
        G1/"audit.py", G1/"common_replay.py", G1/"common_e2e.py",
        G1/"common_dmc.py", G1/"common_view.py", G1/"common_actors.py")}
    factory, opponent = DealFactory(native), Opponent()
    for i in range(args.validation_deals):
        guard.check()
        factory.open("validation", i)
    expected_validation = factory.keys["validation"]
    receipt["validation_deal_key_sha256"] = digest(expected_validation)
    for arm in ARMS:
        receipt["active_arm"] = arm
        arm_run(arm, args, factory, opponent, guard, out, receipt["arms"].setdefault(arm, {}))
        raw = receipt["arms"][arm]["validation"]["deals"]
        need([(r["deal_id"], r["initial_sha256"]) for r in raw] == expected_validation,
             "opponent run lost common validation pairing")
    receipt["active_arm"] = None
    a, b = [receipt["arms"][arm] for arm in ARMS]
    n = min(r["training"]["started_deals"] for r in (a, b))
    need(n > 0 and a["initial_model"] == b["initial_model"], "pair did not share initialization or training deals")
    receipt["pairing"] = {"common_started_train_prefix": n,
                          "common_started_train_prefix_sha256": digest(factory.keys["train"][:n]),
                          "duplicate_partitions_skipped": dict(factory.skipped),
                          "same_initialized_model": True}


def hexsha(value, n):
    return len(value) == n and all(c in "0123456789abcdef" for c in value)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("grok", "codex"), required=True)
    parser.add_argument("--generated-dev-only", action="store_true", required=True)
    parser.add_argument("--env-decisions", type=int, required=True)
    parser.add_argument("--validation-deals", type=int, required=True)
    parser.add_argument("--opponent-source-sha256", required=True)
    parser.add_argument("--walltime-seconds", type=int, required=True)
    parser.add_argument("--rss-cap-mib", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (platform.system() == "Linux" and 512 <= args.env_decisions <= 10_000 and
            4 <= args.validation_deals <= 48 and 1 <= args.walltime_seconds <= 1800 and
            256 <= args.rss_cap_mib <= 2500 and hexsha(args.opponent_source_sha256, 64)):
        parser.error("explicit bounded Linux CPU development budget and reviewed opponent hash required")
    out = args.output
    if out.parent.resolve() != Path("/tmp").resolve() or out.name in ("", ".", ".."):
        parser.error("output must be a new directory directly under /tmp")
    out.mkdir(mode=0o700, exist_ok=False)
    receipt = {"schema": SCHEMA, "opponent": OPPONENT, "generated_dev_only": True,
               "formal_training_or_release": False, "e3": False, "provider": args.cloud_provider,
               "device": "cpu", "arms": {}, "design": {"target_environment_decisions": args.env_decisions,
                    "validation_deals": args.validation_deals, "walltime_seconds": args.walltime_seconds,
                    "rss_cap_mib": args.rss_cap_mib, "train_dealer_base": TRAIN_BASE,
                    "validation_dealer_base": VALIDATION_BASE, "init_seed": INIT, "torch_seed": TORCH_SEED,
                    "replay_seed": REPLAY_SEED, "exploration_seed": EXPLORE_SEED},
               "scope": "same fixed new landlord within a matched DMC A/A+B pair; independent new deals "
                        "and seeds relative to old weak-landlord G2; no across-opponent paired effect, "
                        "adaptive response, public-signal leakage, Full or paper performance claim"}
    journal_path = out/"journal.jsonl.gz"
    with gzip.open(journal_path, "xt", encoding="ascii") as handle:
        guard = Guard(handle, args.walltime_seconds, args.rss_cap_mib*MIB)
        try:
            run(args, receipt, out, guard)
            receipt.update(status="PASS_PAIRED_DEV_ONLY", script_exit_code=0)
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc(file=sys.stderr)
            receipt.update(status="PAIRED_DEV_FAILED", script_exit_code=1,
                           error={"type": type(error).__name__, "message": str(error)})
            guard.event("failure", error=receipt["error"])
        guard.event("finish", status=receipt["status"], code=receipt["script_exit_code"])
    receipt.update(journal_sha256=sha256(journal_path.read_bytes()).hexdigest(),
                   journal_bytes=journal_path.stat().st_size)
    payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)+"\n"
    tmp = out/"receipt.json.partial"
    with tmp.open("x", encoding="ascii") as fp:
        fp.write(payload)
    tmp.rename(out/"receipt.json")
    print(payload, end="", flush=True)
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
