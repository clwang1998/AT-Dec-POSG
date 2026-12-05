"""Bounded offline rank-prediction pilot: Linux cloud CPU, generated development only."""

from argparse import ArgumentParser
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G1 = HERE.parent / "g1"
SCHEMA = "g2-public-residual-offline-prediction-dev-v1"
SPLITS = ("train-dev", "validate-dev", "calibration-dev")
BASE = dict(zip(SPLITS, (2_705_010_000, 2_705_020_000, 2_705_030_000)))
INIT, POLICY, SHUFFLE, BOOTSTRAP = (27_051_001, 27_051_002, 27_051_003, 27_051_004)
LAMBDAS = (0.0, 0.02)
TIE_NLL = 0.005
LR, WIDTH, BATCH = 3e-4, 64, 32
BASELINE_TOL = 2e-13


def need(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(encode(obj).encode("ascii")).hexdigest()


def file_digest(p):
    h = sha256()
    with p.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_rows(p, data):
    n = 0
    with p.open("x", encoding="ascii") as out:
        for row in data:
            out.write(encode(row) + "\n")
            n += 1
        out.flush()
    return {"filename": p.name, "sha256": file_digest(p), "records": n, "bytes": p.stat().st_size}


class Journal:
    def __init__(self, handle, start, walltime):
        self.handle, self.start, self.end = handle, start, start+walltime

    def write(self, event, **kw):
        self.handle.write(encode({"event": event, "elapsed_seconds": time.perf_counter()-self.start,
                                  **kw}) + "\n")
        self.handle.flush()

    def check(self):
        if time.perf_counter() > self.end:
            raise TimeoutError("offline development wall clock cap; preserve partial receipt")


@dataclass(frozen=True)
class State:
    key: tuple
    h: object
    legal_candidates: int
    history_length: int
    unseen: tuple
    size: int
    bottom: tuple


@dataclass(frozen=True)
class Corpus:
    split: str
    states: tuple
    labels: tuple
    initial_deals: tuple
    env_counts: dict
    policy_fingerprint: str
    duplicate_partitions_skipped: int

    @property
    def keys(self):
        return [state.key for state in self.states]

    def receipt(self):
        return {"split": self.split, "generated_deals": self.initial_deals,
                "deduplicated_partitions": self.duplicate_partitions_skipped,
                "decision_key_sha256": digest(self.keys), "decisions": len(self.states),
                "farmer_decisions_by_seat": dict(Counter(s.key[3] for s in self.states)),
                "environment_decisions_by_seat": self.env_counts,
                "over_32_prior_actions": sum(s.key[2] > 32 for s in self.states),
                "multi_candidate_farmers": sum(s.legal_candidates > 1 for s in self.states),
                "script_trajectory_sha256": self.policy_fingerprint}


def generate(split, n, seen, journal):
    states, labels, deals = [], [], []
    env_counts, skipped = Counter(), 0
    trace = sha256()
    for offset in range(10_000):
        if len(deals) == n:
            break
        journal.check()
        seed = BASE[split]+offset
        env = native.Env(None, seed)
        start = env.reset()
        initial = tuple(tuple(sorted(start.all_handcards[seat])) for seat in cv.SEATS) + (
            tuple(sorted(start.three_landlord_cards)),)
        deal_hash = digest(initial)
        if deal_hash in seen:
            skipped += 1
            continue
        seen.add(deal_hash)
        deals.append((seed, deal_hash))
        script = np.random.default_rng([POLICY, seed])
        step = 0
        while not env.done:
            journal.check()
            need(step < STEP_LIMIT, "scripted game exceeded simulator bound")
            info = env.infoset
            seat = info.player_position
            frame_hash = None
            if seat == "landlord":
                action = scripted_landlord(info)
            else:
                frame = bridge.verify_decision(bridge.capture_decision(LegalOnly(info)))
                frame_hash = frame.digest
                key = (split, seed, step, seat, frame_hash)
                unseen, size, bottom = metrics.public_context(frame.view)
                states.append(State(key, frame.packed.h, len(frame.view.candidates),
                                    min(step, cv.WINDOW), unseen, size, bottom))
                # Each rank target is sampled from the corresponding pre-action
                # verifier state, never attached to a model/evaluation input.
                friend = native.E.teammate_position(seat)
                labels.append(tuple(map(int, native.BEL.training_target(info.all_handcards[friend]))))
                action = bridge.action_for(frame, int(script.integers(len(frame.view.candidates))))
            done, _ = env.step(list(action))
            ledger = env.game.card_play_action_seq
            need(done == env.done and len(ledger) == step+1 and ledger[-1][0] == seat
                 and tuple(ledger[-1][1]) == action, "scripted decision not applied by the engine")
            env_counts[seat] += 1
            trace.update(encode((seed, step, seat, action, frame_hash)).encode("ascii") + b"\n")
            step += 1
    need(len(deals) == n and all(any(s.key[3] == seat for s in states) for seat in cv.SEATS[1:]),
         "not enough distinct completed generated deals or missing farmer seat")
    need(len(states) == len(labels) == len({s.key for s in states}), "corpus key collision")
    corpus = Corpus(split, tuple(states), tuple(labels), tuple(deals), dict(env_counts),
                    trace.hexdigest(), skipped)
    journal.write("generated_frozen_corpus", **corpus.receipt())
    return corpus


def features(states):
    return torch.tensor(np.stack([s.h for s in states]), dtype=torch.float32, device="cpu")


def weight_sha(model):
    h = sha256()
    for name, p in model.named_parameters():
        a = p.detach().numpy()
        h.update(encode((name, a.shape, a.dtype.str)).encode("ascii")+b"\0"+a.tobytes())
    return h.hexdigest()


def ordering(corpus, steps):
    rng = np.random.default_rng(SHUFFLE)
    n = len(corpus.states)
    need(n >= 2, "not enough training rows")
    out, pending = [], deque()
    for _ in range(steps):
        while len(pending) < BATCH:
            pending.extend(rng.permutation(n).tolist())
        out.append([pending.popleft() for _ in range(BATCH)])
    return out


def fit(var, lam, train, order, log):
    torch.manual_seed(INIT)
    model = actor_lib.make_public_belief_actor(var, hidden_dim=WIDTH)
    hash0 = weight_sha(model)
    head_params = [*model.observation_encoder.parameters(), *model.rank_head.parameters()]
    optimizer = torch.optim.Adam(head_params, lr=LR)
    x, y = features(train.states), torch.tensor(train.labels, dtype=torch.long, device="cpu")
    stats = None
    for k, batch in enumerate(order, start=1):
        log.check()
        row = torch.tensor(batch, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        stats = model.supervised_terms(x[row], y[row], shrinkage=lam)
        need(all(v.isfinite() for v in stats.values()), "nonfinite offline objective")
        stats["loss"].backward()
        need(all(p.grad is not None and p.grad.isfinite().all() for p in head_params),
             "offline prediction gradient absent or nonfinite")
        norm = torch.nn.utils.clip_grad_norm_(head_params, 5., error_if_nonfinite=True)
        optimizer.step()
        log.write("offline_prediction_update", variant=var, shrinkage=lam, step=k,
                  grad_norm=float(norm), **{key: float(val.detach()) for key, val in stats.items()})
    h = weight_sha(model)
    need(h != hash0, "prediction training did not change any parameter")
    for p in (*model.candidate_encoder.parameters(), *model.score_head.parameters(),
              *model.belief_to_state.parameters()):
        need(p.grad is None, "unexpected online policy gradient")
    return model.eval(), {"initial_parameter_sha256": hash0, "frozen_parameter_sha256": h,
                          "prediction_optimizer_steps": len(order), "policy_optimizer_steps": 0,
                          "train_rank_rows_with_reuse": BATCH * len(order) * len(cv.RANKS),
                          "train_decisions_with_reuse": BATCH * len(order),
                          "loss_final_batch": {key: float(val.detach()) for key, val in stats.items()}}


def predict(model, legal_states, journal):
    result = []
    with torch.inference_mode():
        for off in range(0, len(legal_states), 128):
            journal.check()
            log = model.label_logits(features(legal_states[off:off+128])).log_softmax(-1)
            need(not log.isnan().any() and not log.isposinf().any(), "invalid normalized log probabilities")
            result.append(log.numpy().copy())
    return np.concatenate(result)


def public_reference(states):
    u, s, b = (np.asarray(x, dtype=np.int64) for x in
               zip(*[(p.unseen, p.size, p.bottom) for p in states]))
    ref, support, _ = metrics.public_rank_baseline(u, s, b)
    return u, s, b, ref, support


def score(log, corpus, ref_context):
    u, s, b, _, support = ref_context
    need(np.array_equal(np.isfinite(log), support), "model did not preserve exact public support")
    p = np.exp(log)
    target = np.asarray(corpus.labels, dtype=np.int64)
    return metrics.evaluate_belief(p, target, [item.key[3] for item in corpus.states],
                                   u, s, b, split=metrics.DEV_SPLIT)


def paired_deals(log_a, log_b, corpus):
    """Descriptive paired intervals over deal clusters, not a seed-level CI."""
    label = np.asarray(corpus.labels, dtype=np.int64)
    outcome = label[..., None] == np.arange(5)
    nll = (np.take_along_axis(log_b, label[..., None], axis=-1) -
           np.take_along_axis(log_a, label[..., None], axis=-1)).squeeze(-1).mean(-1)
    brier = ((np.exp(log_a)-outcome)**2-(np.exp(log_b)-outcome)**2).sum(-1).mean(-1)
    deal_ids = np.asarray([state.key[1] for state in corpus.states])
    groups = np.unique(deal_ids)
    masks = [deal_ids == i for i in groups]
    counts = np.asarray([t.sum() for t in masks])
    out = {"clusters": len(groups), "bootstrap_unit": "generated deal", "per_deal": []}
    for i, mask in enumerate(masks):
        out["per_deal"].append({"deal_id": int(groups[i]), "rows": int(counts[i]),
                                "nll_delta": float(nll[mask].mean()),
                                "brier_delta": float(brier[mask].mean())})
    # Very small smoke measures sensitivity, not uncertainty. Do not produce
    # cosmetically precise intervals with a handful of generated clusters.
    rng = np.random.default_rng(BOOTSTRAP)
    resample = (rng.integers(0, len(groups), size=(2000, len(groups)))
                if len(groups) >= 16 else None)
    for label_, vec in (("nll", nll), ("brier", brier)):
        sums = np.asarray([vec[t].sum() for t in masks])
        if resample is not None:
            samples = sums[resample].sum(1) / counts[resample].sum(1)
            ci = [float(x) for x in np.quantile(samples, (.025, .975))]
        else:
            ci = None
        out[label_] = {"decision_weighted_delta_a_minus_b": float(vec.mean()),
                       "paired_deal_bootstrap_95pct": ci}
    return out


def release_artifacts(out, corpus, predictions, instances, context, limit):
    # Export a predetermined complete-deal prefix. Scores always use the
    # entire already frozen calibration set, even when raw export is capped.
    use_deals = set(i for i, _ in corpus.initial_deals[:limit])
    take = [i for i, v in enumerate(corpus.states) if v.key[1] in use_deals]
    _, _, _, ref, support = context
    maps = {
        "legal": write_rows(out/"calibration_legal.jsonl", (
            {"key": v.key, "public_unseen": v.unseen, "public_bottom": v.bottom,
             "public_teammate_size": v.size, "legal_candidates": v.legal_candidates,
             "window_occupied": v.history_length, "prior_p": ref[i].tolist(),
             "public_support": support[i].tolist()}
            for i in take for v in [corpus.states[i]]
        )),
        "predictions": write_rows(out/"calibration_predictions.jsonl", (
            {"key": corpus.states[i].key, "variant": var, "instance": instances[var],
             "probability": np.exp(predictions[var][i]).tolist(),
             "log_probability": [[float(v) if np.isfinite(v) else None for v in row]
                                 for row in predictions[var][i]]}
            for var in ("p0", "r32", "rsnap") for i in take
        )),
        "labels": write_rows(out/"calibration_labels.jsonl", (
            {"key": corpus.states[i].key, "privileged_teammate_rank_count": corpus.labels[i]}
            for i in take
        )),
        "decision_key_sha256": digest([corpus.states[i].key for i in take]),
        "keys_in_export": len(take),
        "deals_in_export": len(use_deals), "all_calibration_deals_exported": len(use_deals) == len(corpus.initial_deals),
        "privacy": "isolated generated-developer artifacts; do not distribute labels as policy inputs",
    }
    return maps


def run(args, out, journal, result):
    global native, cv, bridge, actor_lib, metrics, np, torch, LegalOnly, STEP_LIMIT, scripted_landlord
    need(platform.system() == "Linux", "requires approved Linux cloud CPU")
    result["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    need(len(result["git_commit"]) == 40 and
         all(c in "0123456789abcdef" for c in result["git_commit"]), "missing full source commit")
    result["source_sha256"] = {p.name: file_digest(p) for p in (
        HERE/"public_belief_calibration_dev.py", HERE/"public_belief_actor.py", HERE/"belief_metrics.py",
        G1/"audit.py", G1/"common_view.py", G1/"common_replay.py", G1/"common_e2e.py",
        HERE.parent/"belief"/"belief_actor.py")}
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # imports/CPU setup only; do not run any previous audit.
    np, torch = native.np, native.torch
    import common_view as cv
    import common_replay as bridge
    import public_belief_actor as actor_lib
    import belief_metrics as metrics
    from common_e2e import LegalOnly, STEP_LIMIT, scripted_landlord

    need(not torch.cuda.is_available() and torch.get_num_threads() == 1, "expected CPU-only run")
    torch.use_deterministic_algorithms(True)
    result["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": str(torch.__version__), "actor_schema": actor_lib.ACTOR_SCHEMA,
                         "common_schema": cv.SCHEMA}
    seen = set()
    train = generate("train-dev", args.train_deals, seen, journal)
    validation = generate("validate-dev", args.validation_deals, seen, journal)
    val_context = public_reference(validation.states)
    result["corpora"] = {c.split: c.receipt() for c in (train, validation)}
    order = ordering(train, args.steps)
    keys = train.keys
    result["training_batch_key_order_sha256"] = digest([[keys[i] for i in batch] for batch in order])
    journal.write("fixed_training_batch_order", sha256=result["training_batch_key_order_sha256"],
                  updates=len(order))
    candidates, validation_stats = {}, {}
    torch.manual_seed(INIT)
    p0 = actor_lib.make_public_belief_actor("p0", hidden_dim=WIDTH).eval()
    validation_stats["p0"] = score(predict(p0, validation.states, journal), validation, val_context)
    result["validation_candidates"] = validation_stats
    initial = None
    # Fit the fixed matched grid once and report all candidates. Rsnap's
    # shrinkage will reuse the R32 choice, not its own winning validation cell.
    for lam in LAMBDAS:
        for var in ("r32", "rsnap"):
            model, tr = fit(var, lam, train, order, journal)
            initial = tr["initial_parameter_sha256"] if initial is None else initial
            need(tr["initial_parameter_sha256"] == initial, "matched residual initial weights diverged")
            scored = score(predict(model, validation.states, journal), validation, val_context)
            nll = scored["groups"]["pooled"]["learned"]["log_loss_nats"]
            need(nll is not None, "validation has unscorable true classes")
            key = f"{var}-lambda-{lam}"
            journal.write("candidate_validated", candidate=key, nll=nll, training=tr)
            candidates[var, lam] = (model, tr, nll)
            validation_stats[key] = {"training": tr, "validation_calibration_scores": scored}
    nll_0, nll_2 = [candidates["r32", lam][2] for lam in LAMBDAS]
    chosen = .02 if nll_2 <= nll_0 + TIE_NLL else 0.
    selected = {"p0": p0, **{var: candidates[var, chosen][0] for var in ("r32", "rsnap")}}
    instance = {var: {"variant": var, "frozen_parameter_sha256": weight_sha(model),
                      "initialization_seed": INIT, "shrinkage": chosen if var != "p0" else None}
                for var, model in selected.items()}
    result["freeze"] = {"lambda_for_both_residuals": chosen, "instances": instance,
                        "before_calibration_corpus": True}
    journal.write("model_selection_frozen", **result["freeze"])
    calibration = generate("calibration-dev", args.calibration_deals, seen, journal)
    result["corpora"][calibration.split] = calibration.receipt()
    cal_context = public_reference(calibration.states)
    # Output tensors depend only on generated legal state records; labels
    # are scored only after a complete frozen prediction pass for every arm.
    predicted = {var: predict(model, calibration.states, journal) for var, model in selected.items()}
    need(all(weight_sha(selected[var]) == row["frozen_parameter_sha256"] for var, row in instance.items()),
         "a frozen model changed during calibration")
    np.testing.assert_allclose(np.exp(predicted["p0"]), cal_context[3], rtol=0., atol=BASELINE_TOL)
    result["calibration"] = {var: score(log, calibration, cal_context) for var, log in predicted.items()}
    result["paired_deal_descriptives"] = {
        f"{a}_minus_{b}": paired_deals(predicted[a], predicted[b], calibration)
        for a, b in (("r32", "p0"), ("r32", "rsnap"), ("rsnap", "p0"))
    }
    journal.check()
    result["calibration_artifacts"] = release_artifacts(out, calibration, predicted, instance,
                                                       cal_context, args.export_calibration_deals)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("grok", "codex"), required=True)
    parser.add_argument("--generated-dev-only", action="store_true", required=True)
    parser.add_argument("--profile", choices=("smoke", "expanded"), default="smoke")
    parser.add_argument("--expanded-dev-approved", action="store_true")
    parser.add_argument("--train-deals", type=int)
    parser.add_argument("--validation-deals", type=int)
    parser.add_argument("--calibration-deals", type=int)
    parser.add_argument("--export-calibration-deals", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--walltime-seconds", type=int)
    parser.add_argument("--output", type=Path, required=True, help="exclusive new /tmp directory")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("only the approved Linux cloud CPU is allowed")
    large = args.profile == "expanded"
    if large != args.expanded_dev_approved:
        parser.error("the expanded developer profile needs separately authorized --expanded-dev-approved")
    fields = ("train_deals", "validation_deals", "calibration_deals", "steps", "walltime_seconds")
    defaults = (64, 16, 24, 192, 3600) if large else (8, 4, 4, 16, 240)
    maxima = (256, 64, 64, 512, 7200) if large else (12, 8, 8, 32, 900)
    for field, default, up in zip(fields, defaults, maxima):
        n = getattr(args, field)
        n = default if n is None else n
        if not (2 if field.endswith("_deals") else 1) <= n <= up:
            parser.error(f"invalid bounded development setting: {field}")
        setattr(args, field, n)
    if args.export_calibration_deals is None:
        args.export_calibration_deals = min(args.calibration_deals, 8)
    if not 1 <= args.export_calibration_deals <= args.calibration_deals:
        parser.error("complete calibration deal artifact cap must be within the calibration corpus")
    out = args.output
    if out.parent.resolve() != Path("/tmp").resolve() or out.name in ("", ".", ".."):
        parser.error("output must be a new directory directly under /tmp")
    out.mkdir(mode=0o700, exist_ok=False)
    start = time.perf_counter()
    result = {"schema": SCHEMA, "provider": args.cloud_provider, "profile": args.profile,
              "device": "cpu", "generated_dev_only": True, "policy_optimizer_steps": 0,
              "formal_training_or_release": False,
              "plan": {**{field: getattr(args, field) for field in fields},
                       "lambdas": LAMBDAS, "nll_tie_nats": TIE_NLL, "parameters_width": WIDTH,
                       "learning_rate": LR, "batch_size": BATCH, "initialization_seed": INIT,
                       "script_policy_seed": POLICY, "permutation_seed": SHUFFLE,
                       "export_calibration_deals": args.export_calibration_deals},
              "scope": "offline rank prediction on one scripted distribution; no trained policy rollouts, "
                       "no reward estimation, no old audit, external weights, or sealed inputs"}
    with (out/"progress.jsonl").open("x", encoding="ascii") as handle:
        journal = Journal(handle, start, args.walltime_seconds)
        journal.write("start", plan=result["plan"], profile=args.profile)
        try:
            run(args, out, journal, result)
            result.update(status="PASS_DEV_EXECUTION_ONLY", script_exit_code=0)
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc(file=sys.stderr)
            result.update(status="DEV_FAILED", script_exit_code=1,
                          error={"type": type(error).__name__, "message": str(error)})
        journal.write("finish", status=result["status"], script_exit_code=result["script_exit_code"])
    result.update(elapsed_seconds=time.perf_counter()-start, progress_sha256=file_digest(out/"progress.jsonl"))
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    tmp = out/"receipt.json.partial"
    with tmp.open("x", encoding="ascii") as handle:
        handle.write(payload)
    tmp.rename(out/"receipt.json")
    print(payload, end="", flush=True)
    return result["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
