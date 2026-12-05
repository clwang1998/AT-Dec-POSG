"""Tiny cloud CPU architecture acceptance on newly generated developer deals."""

from argparse import ArgumentParser
from collections import Counter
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
DEALS = (2_704_900_021, 2_704_900_022, 2_704_900_023)
MODEL_SEED = 27_049_040
FIXTURE_POLICY_SEED = 27_049_050
VARIANTS = ("p0", "r32", "rsnap")


def required(condition, why):
    if not bool(condition):
        raise AssertionError(why)


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("ascii")).hexdigest()


def weight_digest(model):
    h = sha256()
    for name, t in model.named_parameters():
        a = t.detach().cpu().contiguous().numpy()
        h.update(name.encode("ascii") + b"\0" + str((a.shape, a.dtype.str)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def rejected(call, substring):
    try:
        call()
    except ValueError as error:
        required(substring in str(error), f"unexpected rejection reason: {error}")
        return str(error)
    raise AssertionError(f"expected rejection: {substring}")


@dataclass(frozen=True)
class Fixture:
    deal: int
    step: int
    frame: object
    target: tuple
    private_swap: object | None
    erased: object | None

    @property
    def key(self):
        return (self.deal, self.step, self.frame.view.seat, self.frame.digest)


def fixtures():
    result, counters = [], Counter()
    env_counts, deals = Counter(), {}
    for seed in DEALS:
        env = native.Env(None, seed)
        env.reset()
        rng = np.random.default_rng([FIXTURE_POLICY_SEED, seed])
        swap_seats = set()
        n = 0
        while not env.done:
            required(n < STEP_LIMIT, "unbounded development deal")
            info = env.infoset
            seat = info.player_position
            if seat == "landlord":
                action = scripted_landlord(info)
            else:
                legal = LegalOnly(info)
                frame = bridge.verify_decision(bridge.capture_decision(legal))
                frame2 = None
                if seat not in swap_seats:
                    alternate = native.hidden_swap(info)
                    if alternate is not None:
                        friend = native.E.teammate_position(seat)
                        required(info.all_handcards[friend] != alternate.all_handcards[friend],
                                 "compatible private swap did not change true teammate ranks")
                        swap_seats.add(seat)
                        frame2 = bridge.capture_decision(LegalOnly(alternate))
                        required(frame2.digest == frame.digest, "private swap changed actor packet")
                        counters["private_swap_pairs"] += 1
                        counters["private_swap_" + seat] += 1
                cut = bridge.capture_decision(legal, fraction=1., deal_seed=seed, next_step=n)
                if cut.digest != frame.digest:
                    bridge.verify_decision(cut)
                    required(np.array_equal(frame.packed.h[:cv.H_SNAPSHOT],
                                            cut.packed.h[:cv.H_SNAPSHOT]) and
                             np.array_equal(frame.packed.candidates, cut.packed.candidates),
                             "history erasure changed legal snapshot or candidate plane")
                    counters["erased_history_pairs"] += 1
                else:
                    cut = None
                friend = native.E.teammate_position(seat)
                label = tuple(int(k) for k in native.BEL.training_target(info.all_handcards[friend]))
                result.append(Fixture(seed, n, frame, label, frame2, cut))
                counters[seat] += 1
                counters["nonempty_public_bottom"] += int(bool(frame.view.bottom))
                counters["after_32_prior_actions"] += int(n > 32)
                action = bridge.action_for(frame, int(rng.integers(len(frame.view.candidates))))
            done, utility = env.step(list(action))
            ledger = env.game.card_play_action_seq
            required(len(ledger) == n+1 and ledger[-1][0] == seat and tuple(ledger[-1][1]) == action,
                     "development environment did not apply the logged action")
            required(done == env.done, "terminal status drift")
            env_counts[seat] += 1
            n += 1
        required(abs(utility) == 1., "unexpected fixed-role utility")
        deals[str(seed)] = {"complete_environment_actions": n}
    required(all(counters[s] > 0 and counters["private_swap_" + s] > 0 for s in cv.SEATS[1:]),
             "insufficient private-swap fixture coverage for both seats")
    required(counters["erased_history_pairs"] > 0 and counters["nonempty_public_bottom"] > 0,
             "public-bottom and history-erasure fixtures required")
    return result, dict(counters), dict(env_counts), deals


def observations(rows):
    return torch.tensor(np.stack([x.packed.h for x in rows]), dtype=torch.float32, device="cpu")


def snapshot_prior(rows, obs):
    contexts = [metrics.public_context(row.frame.view) for row in rows]
    unseen, sizes, bottom = (np.asarray(x, dtype=np.int64) for x in zip(*contexts))
    target = np.asarray([row.target for row in rows], dtype=np.int64)
    reference, support, _ = metrics.public_rank_baseline(unseen, sizes, bottom)
    got_u, got_t, got_b = actor_lib.public_context(obs)
    for got, expected in ((got_u, unseen), (got_t, sizes), (got_b, bottom)):
        np.testing.assert_array_equal(got.numpy(), expected)
    prior = actor_lib.public_rank_log_prior(obs)
    np.testing.assert_array_equal(torch.isfinite(prior).numpy(), support)
    np.testing.assert_array_equal(prior.exp().numpy()[~support], 0.)
    np.testing.assert_allclose(prior.exp().numpy(), reference, rtol=0., atol=2e-13)
    # A dominant singleton and a non-degenerate row both belong in the batch.
    required(np.any(support.sum(-1) == 1) and np.any(support.sum(-1) > 1),
             "calibration cases need both forced and nontrivial ranks")
    required(np.take_along_axis(support, target[..., None], axis=-1).all(),
             "generated label is impossible under the independent public prior")
    return prior, reference, support, torch.from_numpy(target)


class ActorOnly:
    """Test wrapper: model path gets legal tensors, not row or simulator state."""

    def __init__(self, actor):
        self.actor = actor
        self.calls = 0

    def score(self, frame):
        self.calls += 1
        h = observations([frame])
        c = torch.tensor(frame.packed.candidates[None], dtype=torch.float32)
        mask = torch.ones(c.shape[:2], dtype=torch.bool)
        with torch.inference_mode():
            return self.actor(h, c, mask)[0].numpy()


def action_checks(model, rows):
    actor = ActorOnly(model)
    count = 0
    for row in rows:
        if row.private_swap is None:
            continue
        np.testing.assert_array_equal(actor.score(row.frame), actor.score(row.private_swap))
        chosen = bridge.deploy_action(actor, row.frame)
        required(chosen == bridge.deploy_action(actor, row.private_swap) and
                 chosen in row.frame.view.candidates,
                 "private repartition changed deployed action")
        count += 1
    required(count and actor.calls == 4*count, "action test did not run")
    return {"compatible_private_swaps": count, "legal_score_calls": actor.calls}


def gradient_checks(models, obs, target, support):
    result = {}
    for var in ("r32", "rsnap"):
        model = models[var]
        before = weight_digest(model)
        model.zero_grad(set_to_none=True)
        terms = model.supervised_terms(obs, target, shrinkage=.02)
        required(all(t.ndim == 0 and t.isfinite() for t in terms.values()),
                 "nonfinite sparse supervised term")
        required(abs(float(terms["kl_prior"].detach())) <= 2e-13,
                 "zero residual should start with KL=0")
        terms["loss"].backward()
        grad = model.rank_head.weight.grad
        required(grad is not None and grad.isfinite().all() and grad.abs().sum() > 0,
                 "sparse target loss did not reach the rank-head weights")
        required(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()),
                 "nonfinite supervised gradient outside the head")
        required(weight_digest(model) == before, "backward-only probe changed parameters")
        result[var] = {"loss": float(terms["loss"].detach()),
                       "nll": float(terms["nll"].detach()),
                       "kl_prior": float(terms["kl_prior"].detach()),
                       "rank_head_gradient_norm": float(grad.norm()),
                       "parameter_change": False}

    # Preserve each teammate hand's total while moving one card-count to an
    # unsupported rank. This exercises the support guard, not a total guard.
    copied = target.clone()
    bad = None
    for j, sample in enumerate(copied.tolist()):
        for src, v in enumerate(sample):
            if v == 0:
                continue
            for dst, w in enumerate(sample):
                if src != dst and w < 4 and not support[j, dst, w+1]:
                    copied[j, src] -= 1
                    copied[j, dst] += 1
                    bad = j
                    break
            if bad is not None:
                break
        if bad is not None:
            break
    required(bad is not None, "could not construct a total-preserving impossible target")
    negatives = {var: {
        "impossible_target": rejected(lambda: model.supervised_terms(obs, copied), "outside public support"),
        "zero_terminal_observation": rejected(lambda: model.label_logits(torch.zeros_like(obs[:1])),
                                               "remaining-size slots"),
    } for var, model in models.items() if var != "p0"}
    p0 = models["p0"]
    negatives["p0"] = {
        "labels_refused": rejected(lambda: p0.supervised_terms(obs, target), "must not consume hidden"),
        "zero_terminal_observation": rejected(lambda: p0.label_logits(torch.zeros_like(obs[:1])),
                                               "remaining-size slots"),
    }
    return result, negatives


def history_checks(models, rows):
    pairs = [r for r in rows if r.erased is not None]
    full, erased = observations([r.frame for r in pairs]), observations([r.erased for r in pairs])
    r32, snap = models["r32"], models["rsnap"]
    # No optimizer. Set a matching, deterministic nonzero diagnostic head in
    # both actors so zero initialization cannot make the ablation vacuous.
    with torch.no_grad():
        for key, value in r32.state_dict().items():
            torch.testing.assert_close(value, snap.state_dict()[key], rtol=0., atol=0.)
        r32.rank_head.weight.normal_(mean=0., std=.15, generator=torch.Generator().manual_seed(MODEL_SEED+1))
        snap.rank_head.load_state_dict(r32.rank_head.state_dict(), strict=True)
        p32 = r32.label_logits(full).softmax(-1)
        p32_cut = r32.label_logits(erased).softmax(-1)
        p_snap = snap.label_logits(full).softmax(-1)
        p_snap_cut = snap.label_logits(erased).softmax(-1)
        torch.testing.assert_close(p_snap, p_snap_cut, rtol=0., atol=0.)
        max32 = float((p32-p32_cut).abs().max())
        required(max32 > 1e-8, "R32 nonzero diagnostic did not see legal history erasure")
        # Only the residual is snapshot-only. The normal action encoder sees
        # the full history, and remains sensitive under this diagnostic.
        f0 = snap.observation_encoder(full)
        f1 = snap.observation_encoder(erased)
        max_policy = float((f0-f1).abs().max())
        required(max_policy > 1e-8, "Rsnap normal policy path unexpectedly ignored history")
    return {"pairs": len(pairs), "r32_marginal_max_abs_delta": max32,
            "rsnap_marginal_max_abs_delta": 0., "rsnap_policy_state_max_abs_delta": max_policy,
            "diagnostic_residual_written_without_optimizer": True}


def run(receipt):
    global native, cv, np, torch, bridge, metrics, actor_lib, LegalOnly, STEP_LIMIT, scripted_landlord
    required(platform.system() == "Linux", "development verifier requires approved Linux cloud CPU")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    required(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "missing full commit SHA")
    receipt["git_commit"] = commit
    receipt["verifier_source_sha256"] = sha256((HERE/"verify_public_belief_actor.py").read_bytes()).hexdigest()
    receipt["actor_source_sha256"] = sha256((HERE/"public_belief_actor.py").read_bytes()).hexdigest()
    sys.path.insert(0, str(G1))
    import audit as native
    native.load()  # imports and fixed-role wiring only, not its old audit flow
    np, torch = native.np, native.torch
    import common_view as cv
    import common_replay as bridge
    import belief_metrics as metrics
    import public_belief_actor as actor_lib
    from common_e2e import LegalOnly, STEP_LIMIT, scripted_landlord

    required(not torch.cuda.is_available() and torch.get_num_threads() == 1, "not designated CPU-only setup")
    rows, coverage, per_seat, dealt = fixtures()
    receipt.update(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                   g1_schema=cv.SCHEMA, actor_schema=actor_lib.ACTOR_SCHEMA, fixture_coverage=coverage,
                   fixture_environment_decisions_by_seat=per_seat, generated_development_deals=dealt,
                   decision_key_sha256=digest([r.key for r in rows]))
    obs = observations([r.frame for r in rows])
    prior, reference, support, target = snapshot_prior(rows, obs)
    models, initial = {}, {}
    for var in VARIANTS:
        torch.manual_seed(MODEL_SEED)
        model = models[var] = actor_lib.make_public_belief_actor(var, hidden_dim=32).eval()
        with torch.inference_mode():
            log = model.label_logits(obs)
            torch.testing.assert_close(log, prior, rtol=0., atol=0.)
            probs = log.softmax(-1).numpy()
        np.testing.assert_array_equal(probs[~support], 0.)
        np.testing.assert_allclose(probs, reference, rtol=0., atol=2e-13)
        initial[var] = {"p0_equivalent_at_initialization": True,
                        "private_swap": action_checks(model, rows),
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "parameter_sha256": weight_digest(model),
                        "max_abs_prob_difference_to_reference": float(np.abs(probs-reference).max())}
    receipt["independent_math_and_initialization"] = {
        "baseline": "belief_metrics exact-integer combinatorial hypergeometric",
        "states": len(rows), "all_rank_cells": int(support.size),
        "impossible_rank_cells": int((~support).sum()), "singleton_ranks": int((support.sum(-1) == 1).sum()),
        "actors": initial,
    }
    receipt["backward_only"], receipt["negative_checks"] = gradient_checks(models, obs, target, support)
    receipt["residual_only_history_ablation"] = history_checks(models, rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-provider", choices=("grok", "codex"), required=True)
    parser.add_argument("--generated-dev-only", action="store_true", required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    receipt = {"schema": "g2-public-belief-architecture-acceptance-v1", "provider": args.cloud_provider,
               "device": "cpu", "generated_dev_only": args.generated_dev_only, "optimizer_steps": 0,
               "model_initialization_seed": MODEL_SEED,
               "scope": "architecture only; no policy training, checkpoints, old audit or sealed inputs"}
    try:
        run(receipt)
        receipt.update(status="PASS_DEV_ARCHITECTURE", script_exit_code=0)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        receipt.update(status="DEV_ARCHITECTURE_FAILED", script_exit_code=1,
                       error={"type": type(error).__name__, "message": str(error)})
    receipt["elapsed_seconds"] = round(time.perf_counter()-start, 6)
    print(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False), flush=True)
    return receipt["script_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
