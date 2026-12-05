"""Four-arm, one-node public-shedding development diagnostic; cloud CPU only."""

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
SCHEMA = "g2-public-shedding-four-arm-development-v1"
OPPONENT = "public-shedding-v1"
ARMS = ("h", "p0", "dmc_a", "dmc_ab")
FAMILY = {"h": "h_family", "p0": "h_family", "dmc_a": "dmc_family", "dmc_ab": "dmc_family"}
SEATS = ("landlord", "landlord_up", "landlord_down")
BASE_VALIDATION = 2_716_000_000
SPAN = 20_000
MIB = 1024**2


def need(ok, why):
    if not bool(ok):
        raise RuntimeError(why)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(encoded(obj).encode("ascii")).hexdigest()


def hexsha(value, n):
    return len(value) == n and all(c in "0123456789abcdef" for c in value)


def seed_plan(group):
    out = {}
    for offset, family in enumerate(("h_family", "dmc_family")):
        i = 2*group + offset
        init = 27_161_001 + 16*i
        out[family] = {"dealer_base": BASE_VALIDATION + (1+i)*SPAN, "init_seed": init,
                       "torch_seed": init+1, "replay_seed": init+2, "exploration_seed": init+3}
    return out


class Guard:
    def __init__(self, fp, seconds, rss_mib):
        self.fp, self.t0 = fp, time.perf_counter()
        self.deadline, self.rss_cap = self.t0+seconds, rss_mib*MIB
        self.events = 0

    def check(self, memory=False):
        if time.perf_counter() > self.deadline:
            raise TimeoutError("bounded development walltime exceeded")
        if memory:
            reading = rss()
            need(reading["process_lifetime_peak_rss_bytes"] <= self.rss_cap, "development RSS cap exceeded")
            cgroup = reading["cgroup"]
            if cgroup["max_bytes"] is not None and cgroup["current_bytes"] is not None:
                need(cgroup["current_bytes"] < .90*cgroup["max_bytes"], "cgroup memory exceeds 90%")
            return reading
        return None

    def write(self, event, **data):
        self.fp.write(encoded({"event": event, "clock": round(time.perf_counter()-self.t0, 5), **data})+"\n")
        self.events += 1
        if self.events % 32 == 0 or event in ("arm_complete", "failed", "finish"):
            self.fp.flush()


def rss():
    current = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                current = int(line.split()[1])*1024
                break
    except OSError:
        pass
    cgroup = {}
    for item in ("current", "max"):
        try:
            raw = Path("/sys/fs/cgroup", f"memory.{item}").read_text().strip()
        except OSError:
            raw = ""
        cgroup[item+"_bytes"] = int(raw) if raw.isdigit() else None
    return {**base.memory(), "sampled_process_current_rss_bytes": current, "cgroup": cgroup}


class Dealer:
    """Two family-specific train enumerations and one pre-reserved validation panel."""

    def __init__(self, env_class, plan):
        self.env_class = env_class
        self.base = {"validation": BASE_VALIDATION, **{name: p["dealer_base"] for name, p in plan.items()}}
        self.keys = {name: [] for name in self.base}
        self.seen = set()
        self.offset, self.skipped = Counter(), Counter()

    def new_env(self, seed):
        env = self.env_class(None, seed)
        info = env.reset()
        partition = [tuple(sorted(info.all_handcards[s])) for s in SEATS]
        partition.append(tuple(sorted(info.three_landlord_cards)))
        return env, digest(partition)

    def open(self, split, index):
        keys = self.keys[split]
        need(0 <= index <= len(keys), "nonsequential development deal request")
        if index < len(keys):
            deal, expected = keys[index]
            env, h = self.new_env(deal)
            need(h == expected, "requested paired development deal changed")
            return pair.Episode(env, deal, h)
        while self.offset[split] < SPAN:
            deal = self.base[split]+self.offset[split]
            self.offset[split] += 1
            env, h = self.new_env(deal)
            if h in self.seen:
                self.skipped[split] += 1
                continue
            self.seen.add(h)
            keys.append((deal, h))
            return pair.Episode(env, deal, h)
        raise RuntimeError("generated dealer namespace exhausted")


class Landlord:
    """Audited typed policy with the frozen opponent's restricted projection."""

    def __init__(self):
        need(tuple(opponent_lib.PUBLIC_FIELDS) == pair.LANDLORD_FIELDS and opponent_lib.SHEDDING == OPPONENT,
             "pinned stronger landlord's identity/fields changed")
        self.moves, self.swaps = Counter(), Counter()

    def action(self, info, arm, phase):
        proxy = pair.LandlordProxy(info)
        try:
            proxy.all_handcards
        except AssertionError:
            pass
        else:
            raise AssertionError("landlord proxy exposes hidden farmers")
        view = opponent_lib.view_from_infoset(proxy)
        chosen = opponent_lib.choose_landlord(OPPONENT, view)
        need(chosen in view.candidates and list(chosen) in info.legal_actions,
             "stronger landlord chose nonreferee action")
        key = (arm, phase)
        self.moves[key] += 1
        if self.swaps[key] == 0:
            alternate = pair.compatible_farmer_swap(info)
            if alternate is not None:
                need(alternate.all_handcards["landlord_up"] != info.all_handcards["landlord_up"],
                     "private swap fixture did not change rank allocation")
                view2 = opponent_lib.view_from_infoset(pair.LandlordProxy(alternate))
                need(view == view2 and opponent_lib.choose_landlord(OPPONENT, view2) == chosen,
                     "private farmer repartition affected stronger landlord")
                self.swaps[key] += 1
        return chosen

    def receipt(self, arm):
        info = {p: {"verified_legal_actions": self.moves[arm, p],
                    "compatible_private_swap_checks": self.swaps[arm, p]}
                for p in ("train", "reload", "validation")}
        need(all(v["verified_legal_actions"] and v["compatible_private_swap_checks"] for v in info.values()),
             "landlord legality and isolation not exercised in all phases")
        return info


def advance(ep, opponent, agent, arm, phase, *, clock=None, seeds=None, frames=None):
    """Strict superset of the audited pair's turn boundary, adding H/P0 sidecars.

    No imported runner is rewired. All arms and phases use this dispatcher; only
    the appropriate typed replay sidecar is collected AFTER legal scoring.
    """
    need(ep.step < STEP_LIMIT, "unbounded generated episode")
    info = ep.env.infoset
    seat = info.player_position
    need(seat == ep.env.acting_position and seat in SEATS, "referee seat drift")
    frame = None
    if seat == "landlord":
        action = opponent.action(info, arm, phase)
    else:
        frame = bridge.capture_decision(LegalOnly(info))
        if frames is not None:
            frames.setdefault(seat, frame)
        if clock is None:
            action = bridge.deploy_action(agent, frame)
        else:
            bridge.verify_decision(frame)
            k = [seeds["exploration_seed"], ep.seed, ep.step, SEATS.index(seat)]
            n = len(frame.view.candidates)
            if n > 1 and np.random.default_rng([*k, 0]).random() < base.EPSILON:
                index = int(np.random.default_rng([*k, 1]).integers(n))
            else:
                scores = agent.score(frame)
                need(scores.shape == (n,) and np.isfinite(scores).all(), "invalid legal actor scores")
                index = int(scores.argmax())
            action = bridge.action_for(frame, index)
            context = dmc.labels(info, action) if arm.startswith("dmc") else bridge.critic_features(info)
            ep.samples.append(base.Captured(frame, index, context, None, *clock))
    need(list(action) in info.legal_actions, "action not listed by referee")
    done, utility = ep.env.step(list(action))
    ep.step += 1
    ep.counts[seat] += 1
    ledger = ep.env.game.card_play_action_seq
    need(done == ep.env.done and len(ledger) == ep.step and ledger[-1][0] == seat
         and tuple(ledger[-1][1]) == action, "referee applied a different action")
    need(utility in (-1., 1.) if done else utility == 0., "unexpected referee utility")
    base.decision_hash(ep.trace, ep.seed, ep.step-1, seat, action, frame)
    return done, utility


def finish_replay(ep, arm, replay, utility, clock):
    is_dmc = arm.startswith("dmc")
    for i, row in enumerate(ep.samples):
        if is_dmc:
            transition = bridge.make_dmc_row(row.frame, row.index, utility=utility, labels=row.train_context)
        else:
            nxt = ep.samples[i+1] if i+1 < len(ep.samples) else None
            transition = bridge.make_h_row(
                row.frame, row.index, reward=0. if nxt else utility, next_frame=nxt.frame if nxt else None,
                critic=row.train_context, next_critic=nxt.train_context if nxt else None, label=None,
            )
        replay.append(transition, row, clock)


class Learner:
    def __init__(self, arm, seeds):
        self.arm = arm
        self.is_dmc = arm.startswith("dmc")
        cls = dmc.DmcAgent if self.is_dmc else (public.PublicBeliefAgent if arm == "p0" else v2.HAgent)
        self.agent, self.cls = cls(arm, seed=seeds["init_seed"]), cls
        torch.manual_seed(seeds["torch_seed"])
        self.rng = np.random.default_rng(seeds["replay_seed"])
        self.replay = base.Replay()
        self.trace = sha256()
        self.rows, self.active_b, self.p0_terminal = 0, 0, 0
        self.minimum_retained = base.REPLAY_ROWS
        self.update_seconds = 0.

    def facts(self):
        return base.model_facts(base.agent_modules(self.agent, self.is_dmc))

    def update(self, clock, guard):
        guard.check(memory=True)
        retained = len(self.replay.items)
        need(retained >= base.BATCH_SIZE, "fixed update clock lacks full completed replay batch")
        self.minimum_retained = min(self.minimum_retained, retained)
        slots = self.rng.choice(retained, base.BATCH_SIZE, replace=False).tolist()
        rows = [self.replay.items[i][0] for i in slots]
        before = self.agent.updates
        if not self.is_dmc:
            need(all(r.label is None for r in rows), "unexpected hidden rank labels in H/P0")
        t = time.perf_counter()
        stats = self.agent.update(rows)
        self.update_seconds += time.perf_counter()-t
        need(self.agent.updates == before+1 and stats["rows"] == base.BATCH_SIZE, "unexpected learner step count")
        if self.is_dmc:
            witness = [r.selected_input_sha256 for r in rows]
            actual = dmc._input_sha(np.stack([r.z for r in rows]), np.stack([r.x for r in rows]))
            need(stats["selected_row_sha256"] == witness and stats["learner_input_sha256"] == actual,
                 "DMC learner tensor provenance changed")
            sg, rg = (stats["head_grad_norms"][k] for k in ("coord_sender_head", "coord_receiver_head"))
            need(stats["coord_loss_enabled"] == (self.arm == "dmc_ab") and
                 (self.arm != "dmc_a" or sg == rg == 0.), "DMC B treatment changed")
            self.active_b += int(sg > 0 and rg > 0)
        else:
            witness = [[r.frame.digest, r.index, None if r.terminal else r.next_frame.digest,
                        r.terminal, r.reward] for r in rows]
            actual = None
            need(stats["optimizer_steps"] == {"actor_policy_adam": 1, "critic_adam": 1,
                                              "actor_belief_adam": 0, "total": 2}
                 and stats["belief_substeps"] == 0 and stats["belief_loss"] is None, "unexpected H/P0 supervision")
            if self.arm == "p0":
                terminal = sum(r.terminal for r in rows)
                need(stats["terminal_target_forward_rows"] == 0 and
                     stats["terminal_zero_continuation_rows"] == terminal and
                     stats["target_forward_rows"]+terminal == len(rows), "P0 terminal guard drift")
                self.p0_terminal += terminal
        key = digest([self.arm, clock, self.agent.updates, slots, witness, actual])
        self.trace.update(bytes.fromhex(key))
        self.rows += len(rows)
        guard.write("u", a=self.arm, d=clock, i=self.agent.updates, r=retained, sha=key)


def checkpoint_and_validation(arm, learner, dealer, opponent, guard, path, args, outcome):
    learner.agent.save(path)
    deployed = learner.cls.load(path, arm=arm)
    # Check the live/roundtrip identity on predeclared first validation initial
    # deal. Outcomes from this two-seat prefix are never scored or used to tune.
    fixture, frames = dealer.open("validation", 0), {}
    while len(frames) < 2 and not fixture.env.done:
        guard.check()
        advance(fixture, opponent, deployed, arm, "reload", frames=frames)
    need(set(frames) == set(SEATS[1:]), "roundtrip missed a farmer seat")
    for frame in frames.values():
        np.testing.assert_array_equal(learner.agent.score(frame), deployed.score(frame))
    outcome["checkpoint"] = {
        "filename": path.name, "sha256": base.file_hash(path), "bytes": path.stat().st_size,
        "exact_scores_on_both_farmer_seats": True,
        "retained_only_under_local_dev_output": args.retain_development_checkpoints,
        "relative_development_path": f"development-checkpoints/{path.name}"
        if args.retain_development_checkpoints else None,
    }
    memory_before = guard.check(memory=True)
    t0, c0 = time.perf_counter(), time.process_time()
    deals = []
    for i in range(args.validation_deals):
        ep = dealer.open("validation", i)
        while not ep.env.done:
            guard.check()
            _, utility = advance(ep, opponent, deployed, arm, "validation")
        deal = pair.finish(ep, utility)
        deals.append(deal)
        guard.write("validation_deal", a=arm, d=deal["deal_id"], u=deal["utility"], adp=deal["adp"],
                    n=deal["environment_decisions"], sha=deal["trajectory_sha256"])
    w = sum(d["utility"] > 0 for d in deals)
    minimum = (len(deals)+9)//10
    outcome["validation"] = {"deals": deals, "farmer_wins": w, "farmer_losses": len(deals)-w,
                             "farmer_wp": w/len(deals), "farmer_adp": sum(d["adp"] for d in deals)/len(deals),
                             "min_count_each_outcome": minimum,
                             "non_saturated": min(w, len(deals)-w) >= minimum}
    return {"validation_wall_seconds": time.perf_counter()-t0,
            "validation_cpu_seconds": time.process_time()-c0,
            "pre_validation_memory": memory_before, "final_memory": guard.check(memory=True)}


def run_arm(arm, seeds, args, dealer, opponent, guard, out, receipt):
    family, is_dmc = FAMILY[arm], arm.startswith("dmc")
    result = receipt["arms"][arm] = {"seed_family": family}
    mem0, init_t = guard.check(memory=True), time.perf_counter()
    learner = Learner(arm, seeds)
    init_s = time.perf_counter()-init_t
    result["initial_model"] = learner.facts()
    guard.write("arm_start", a=arm)
    trace, counts = sha256(), Counter()
    ep, started, accounted, returned = None, 0, 0, 0
    t0, c0 = time.perf_counter(), time.process_time()
    for n in range(1, args.env_decisions+1):
        guard.check(memory=n % 128 == 0)
        if ep is None:
            ep = dealer.open(family, started)
            started += 1
        seat = ep.env.acting_position
        done, utility = advance(ep, opponent, learner.agent, arm, "train",
                                clock=(n, learner.agent.updates), seeds=seeds)
        counts[seat] += 1
        if done:
            finish_replay(ep, arm, learner.replay, utility, n)
            accounted += ep.step
            returned += 1
            trace.update(ep.trace.digest())
            guard.write("train_deal", a=arm, n=n, d=ep.seed, u=utility, sha=ep.trace.hexdigest())
            ep = None
        if n >= base.WARMUP and (n-base.WARMUP) % base.UPDATE_INTERVAL == 0:
            learner.update(n, guard)
            result["last_completed_update"] = {"i": learner.agent.updates, "clock": n}
    train_wall, train_cpu = time.perf_counter()-t0, time.process_time()-c0
    mem1 = guard.check(memory=True)
    target_updates = 1+(args.env_decisions-base.WARMUP)//base.UPDATE_INTERVAL
    need(learner.rows == target_updates*base.BATCH_SIZE and learner.agent.updates == target_updates,
         "arm deviated from fixed sample/update budget")
    need(learner.active_b > 0 if arm == "dmc_ab" else learner.active_b == 0, "B head gradient coverage failed")
    need(arm != "p0" or learner.p0_terminal > 0, "P0 terminal handling was not exercised")
    tail = ep.step if ep else 0
    unsampled = len(ep.samples) if ep else 0
    need(accounted+tail == n and started == returned+bool(ep) and
         learner.replay.inserted+unsampled == sum(counts[s] for s in SEATS[1:]),
         "exposure/replay/tail accounting diverged")
    if ep:
        trace.update(ep.trace.digest())
    result["training"] = {
        "environment_decisions": n, "decisions_by_seat": dict(counts), "learner_updates": learner.agent.updates,
        "sampled_replay_rows_with_reuse": learner.rows, "started_deals": started, "completed_deals": returned,
        "pending_environment_decisions": tail, "pending_unsampled_farmer_rows": unsampled,
        "training_deal_key_sha256": digest(dealer.keys[family][:started]),
        "training_episode_trace_sha256": trace.hexdigest(), "ordered_update_sha256": learner.trace.hexdigest(),
        "replay": learner.replay.stats(), "minimum_retained_rows_at_update": learner.minimum_retained,
        "dmc_updates_with_both_b_gradients": learner.active_b if is_dmc else None,
        "p0_live_target_terminal_exclusions": learner.p0_terminal if arm == "p0" else None,
        "hidden_rank_labels_on_h_or_p0_sampled_rows": None if is_dmc else 0,
        "optimizer_steps": base.optimizer_steps(arm, target_updates, 0),
    }
    if not is_dmc:
        need(learner.agent.optimizer_step_counts == result["training"]["optimizer_steps"], "H/P0 step totals drifted")
    result["final_model"] = learner.facts()
    key = "general_model" if is_dmc else "actor"
    need(result["final_model"][key]["parameters_sha256"] != result["initial_model"][key]["parameters_sha256"],
         "policy parameters did not update")
    filename = f"stronger-group-{args.seed_group}-{arm}-{n}-development.pt"
    if args.retain_development_checkpoints:
        path = out/"development-checkpoints"
        path.mkdir(mode=0o700, exist_ok=True)
        validation_profile = checkpoint_and_validation(arm, learner, dealer, opponent, guard, path/filename, args, result)
    else:
        with TemporaryDirectory(prefix=f"no-retention-{arm}-", dir=out) as temp:
            validation_profile = checkpoint_and_validation(arm, learner, dealer, opponent, guard,
                                                            Path(temp)/filename, args, result)
    result["opponent_checks"] = opponent.receipt(arm)
    result["resources"] = {
        "initialization_wall_seconds": init_s, "training_wall_seconds": train_wall, "training_cpu_seconds": train_cpu,
        "training_decisions_per_second": n/max(train_wall, 1e-9),
        "learner_wall_seconds": learner.update_seconds,
        "start_memory": mem0, "train_end_memory": mem1, **validation_profile,
        "process_memory_note": "lifetime high-water across sequential arms plus sampled RSS and cgroup readings",
    }
    guard.write("arm_complete", a=arm, x=result["training"], resources=result["resources"])


def run(args, receipt, out, guard):
    global np, torch, pair, base, dmc, v2, public, bridge, opponent_lib, STEP_LIMIT, LegalOnly
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    need(hexsha(commit, 40), "missing full source commit")
    receipt["git_commit"] = commit
    source = HERE/"development_landlords.py"
    need(sha256(source.read_bytes()).hexdigest() == args.opponent_source_sha256,
         "pinned reviewed landlord source hash mismatch")
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # import wiring only; the historical audit is never invoked
    np, torch = native.np, native.torch
    import common32_pilot as base
    import bounded_online_opponents as pair
    import development_landlords as opponent_lib
    import common_dmc as dmc
    import common_maddpg_v2 as v2
    import public_belief_maddpg as public
    import common_replay as bridge
    from common_e2e import STEP_LIMIT, LegalOnly

    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "approved CPU-only expected")
    need((base.WARMUP, base.UPDATE_INTERVAL, base.BATCH_SIZE, base.REPLAY_ROWS,
          base.REPLAY_BYTES, base.EPSILON) == (256, 64, 32, 512, 128*MIB, .05), "frozen schedule drift")
    torch.use_deterministic_algorithms(True)
    receipt["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                          "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads()}
    receipt["source_sha256"] = {str(p.relative_to(ROOT)): base.file_hash(p) for p in (
        HERE/"bounded_stronger_four.py", source, HERE/"bounded_online_opponents.py",
        HERE/"common32_pilot.py", HERE/"common_maddpg_v2.py", HERE/"public_belief_maddpg.py",
        HERE/"public_belief_actor.py", G1/"audit.py", G1/"common_replay.py", G1/"common_view.py",
        G1/"common_maddpg.py", G1/"common_dmc.py", G1/"common_actors.py", G1/"common_e2e.py",
        ROOT/"doudizhu/DMC/dmc/models.py", ROOT/"doudizhu/DMC/env/game.py",
        ROOT/"doudizhu/DMC/env/env.py", HERE.parent/"belief"/"belief_actor.py",
        ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/agent.py",
        ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/encoding.py",
        ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/environment.py",
        ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/networks.py",
        ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg/replay.py")}
    receipt["opponent"] = {"id": OPPONENT, "view_schema": opponent_lib.SCHEMA,
                           "source_sha256": args.opponent_source_sha256}
    receipt["replay_schema"] = bridge.SCHEMA
    dealer, opponent = Dealer(native.Env, receipt["seed_plan"]), Landlord()
    for i in range(args.validation_deals):
        guard.check()
        dealer.open("validation", i)
    keys = dealer.keys["validation"]
    receipt["validation_deal_key_sha256"] = digest(keys)
    for arm in ARMS:
        receipt["active_arm"] = arm
        run_arm(arm, receipt["seed_plan"][FAMILY[arm]], args, dealer, opponent, guard, out, receipt)
        observed = [(d["deal_id"], d["initial_sha256"]) for d in receipt["arms"][arm]["validation"]["deals"]]
        need(observed == keys, "validation lost initial-deal identity")
    receipt["active_arm"] = None
    receipt["within_family_pairing"] = {}
    for family in ("h_family", "dmc_family"):
        matches = [a for a in ARMS if FAMILY[a] == family]
        starts = {a: receipt["arms"][a]["training"]["started_deals"] for a in matches}
        common = min(starts.values())
        need(common > 0 and len(dealer.keys[family]) == max(starts.values()), "training panel identity drift")
        receipt["within_family_pairing"][family] = {
            "arms": matches, "started_deals": starts, "common_started_prefix": common,
            "common_started_prefix_sha256": digest(dealer.keys[family][:common])}
    a, ab = (receipt["arms"][m] for m in ("dmc_a", "dmc_ab"))
    need(a["initial_model"] == ab["initial_model"] and
         a["training"]["optimizer_steps"] == ab["training"]["optimizer_steps"], "DMC matched pair changed")
    receipt["duplicate_partitions_skipped"] = dict(dealer.skipped)
    names = [arm for arm in ARMS if not receipt["arms"][arm]["validation"]["non_saturated"]]
    receipt["non_saturation"] = {"all_pass": not names, "arms_outside_screen": names,
                                 "design": "each arm requires at least ceil(10% × N) wins and losses",
                                 "interpretation": "single fixed opponent and bounded development screen; "
                                                   "never tune or sign a confirmatory design to force a pass"}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cloud-provider", choices=("grok", "codex"), required=True)
    p.add_argument("--generated-dev-only", action="store_true", required=True)
    p.add_argument("--seed-group", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--env-decisions", type=int, required=True)
    p.add_argument("--validation-deals", type=int, choices=(48, 96), required=True)
    p.add_argument("--walltime-seconds", type=int, required=True)
    p.add_argument("--rss-cap-mib", type=int, required=True)
    p.add_argument("--opponent-source-sha256", required=True)
    p.add_argument("--retain-development-checkpoints", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not (platform.system() == "Linux" and 512 <= args.env_decisions <= 10_000 and
            1 <= args.walltime_seconds <= 1800 and 256 <= args.rss_cap_mib <= 2500 and
            hexsha(args.opponent_source_sha256, 64)):
        p.error("explicit bounded Linux cloud resources and pinned opponent source required")
    out = args.output
    if out.parent.resolve() != Path("/tmp").resolve() or out.name in ("", ".", ".."):
        p.error("output must be a new directory directly under /tmp")
    out.mkdir(mode=0o700, exist_ok=False)
    result = {"schema": SCHEMA, "provider": args.cloud_provider, "device": "cpu",
              "seed_group": args.seed_group, "seed_plan": seed_plan(args.seed_group),
              "generated_dev_only": True, "formal_training_or_release": False, "e3": False,
              "target_environment_decisions": args.env_decisions, "validation_deals": args.validation_deals,
              "validation_seed_base": BASE_VALIDATION, "arms": {},
              "walltime_seconds": args.walltime_seconds, "rss_cap_mib": args.rss_cap_mib,
              "schedule": {"warmup": 256, "interval": 64, "batch_size": 32, "replay_row_cap": 512,
                           "replay_packed_byte_cap": 128*MIB, "epsilon_uniform": .05,
                           "expected_updates_per_arm": 1+(args.env_decisions-256)//64},
              "requested_retention": args.retain_development_checkpoints,
              "pairing_scope": "common validation identities across groups, matched seed domains within each "
                               "algorithm family, disjoint training seed domains across families/groups; "
                               "different policies need not generate the same training trajectory",
              "scope": "new stronger fixed legal opponent; sizing and saturation only; "
                       "no upload, external data, checkpoint selection, E3 or formal training"}
    journal_path = out/"journal.jsonl.gz"
    with gzip.open(journal_path, "xt", encoding="ascii") as fp:
        guard = Guard(fp, args.walltime_seconds, args.rss_cap_mib)
        try:
            run(args, result, out, guard)
            result.update(status="PASS_DEV_EXECUTION_ONLY", script_exit_code=0)
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc(file=sys.stderr)
            result.update(status="DEV_FAILED", script_exit_code=1,
                          error={"type": type(error).__name__, "message": str(error)})
            guard.write("failed", active_arm=result.get("active_arm"), error=result["error"])
        guard.write("finish", status=result["status"], script_exit_code=result["script_exit_code"])
    result.update(journal_sha256=sha256(journal_path.read_bytes()).hexdigest(),
                  journal_bytes=journal_path.stat().st_size, journal_events=guard.events,
                  elapsed_seconds=time.perf_counter()-guard.t0)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n"
    temp = out/"receipt.json.partial"
    with temp.open("x", encoding="ascii") as fp:
        fp.write(payload)
    temp.rename(out/"receipt.json")
    print(payload, end="", flush=True)
    return result["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
