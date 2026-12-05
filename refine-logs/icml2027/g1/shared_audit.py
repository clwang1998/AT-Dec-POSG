"""Cloud CPU acceptance probe for the shared G1 input contract, generated development deals only."""
from argparse import ArgumentParser
from collections import Counter
from copy import copy
from dataclasses import replace
import hashlib
import json
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import audit as native


DEV_SEEDS = tuple(range(261205901, 261205917))
WITNESS_SEED = 261206000
ACTION_RNG_OFFSET = 530000
POLICY_KEYS = {"h", "belief", "dmc_a", "dmc_ab"}
LEGAL_FIELDS = frozenset((
    "player_position", "player_hand_cards", "three_landlord_cards",
    "played_cards", "card_play_action_seq", "legal_actions",
))


class StrictPublic:
    """Keep the deployment boundary honest: reads beyond six engine fields fail."""
    def __init__(self, obj):
        self._fields = {name: getattr(obj, name) for name in LEGAL_FIELDS}

    def __getattr__(self, name):
        if name not in self._fields:
            raise AssertionError(f"read outside legal projection: {name}")
        return self._fields[name]


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def static(view):
    return view.seat, view.own, view.bottom, view.played, view.candidates, view.unseen, view.remaining


def check_views(info, seed, step, cv, counts):
    ref = cv.capture(StrictPublic(info))
    require(ref == cv.capture(info), "projection and ordinary capture differ")
    require(ref.seat == info.player_position, "actor seat differs")
    require(ref.own == tuple(sorted(info.player_hand_cards)), "own hand differs")
    require(ref.bottom == tuple(sorted(info.three_landlord_cards)), "public bottom ledger differs")
    expected_played = tuple(tuple(sorted(info.played_cards[seat])) for seat in native.SEATS)
    require(ref.played == expected_played, "per-seat public played multisets differ")
    require(ref.remaining == tuple(info.num_cards_left_dict[seat] for seat in native.SEATS),
            "remaining counts differ")
    require(ref.candidates == tuple(sorted(set(tuple(sorted(a)) for a in info.legal_actions))),
            "candidate moves differ")

    events = tuple((who, tuple(sorted(cards))) for who, cards in info.card_play_action_seq[-cv.WINDOW:])
    require(len(info.card_play_action_seq) == step, "decision key misaligned")
    require(len(ref.trace) == cv.WINDOW, "history shape")
    expected = (None,) * (cv.WINDOW - len(events)) + events
    actual = tuple(None if e is None else (e.seat, e.cards) for e in ref.trace)
    require(expected == actual, "recent trace event, seat, pass or padding mismatch")
    require(cv.ablate(ref, 0, deal_seed=seed, next_step=step) == ref, "p=0 modified legal record")

    alt = native.hidden_swap(info)
    if alt is not None:
        require(alt.all_handcards != info.all_handcards, "private-swap intervention failed")
        require(cv.capture(alt) == ref, "private partition leaked into common input")
        counts["hidden_swaps"] += 1

    reordered = copy(info)
    reordered.legal_actions = list(reversed(info.legal_actions))
    require(cv.capture(reordered) == ref, "candidate order influences canonical record")

    teammate = native.E.teammate_position(ref.seat)
    masked = cv.ablate(ref, 1, deal_seed=seed, next_step=step)
    require(static(masked) == static(ref), "history masking changed snapshot or candidates")
    changed = 0
    for original, observed in zip(ref.trace, masked.trace):
        if original is not None and original.seat == teammate:
            require(observed is not None and observed.seat == original.seat and observed.cards is None,
                    "masked teammate payload was not marked as erased")
            changed += 1
            counts["masked_passes" if not original.cards else "masked_plays"] += 1
        else:
            require(observed == original, "mask reached padding or non-teammate")
    require((masked != ref) == (changed > 0), "unexpected semantic change under full mask")
    counts[ref.seat] += 1
    counts["multi_candidate"] += len(ref.candidates) > 1
    counts["over_window"] += step > cv.WINDOW
    counts["left_padded"] += len(events) < cv.WINDOW
    counts["contains_visible_pass"] += any(e is not None and e.cards == () for e in ref.trace)
    counts["has_masked_payload"] += changed > 0
    return ref, alt, masked


def check_packed(view, cv):
    np = native.np
    packed = cv.pack(view)
    n = len(view.candidates)
    for name, shape in (("h", (cv.H_DIM,)), ("candidates", (n,54)),
                        ("dmc_z", (n,40,54)), ("dmc_x", (n,15))):
        arr = getattr(packed, name)
        require(arr.shape == shape and arr.dtype == np.float32 and np.isfinite(arr).all(), name)
    require(cv.recover_h(packed) == view, "H/belief view cannot recover every field")
    require(cv.recover_dmc(packed) == view, "DMC view cannot recover every field")
    np.testing.assert_array_equal(packed.candidates, packed.dmc_z[:,0,:])
    return packed


def same_packed(a, b):
    for k in ("h", "candidates", "dmc_x", "dmc_z"):
        native.np.testing.assert_array_equal(getattr(a,k), getattr(b,k))


def logits(models, packed, adapters):
    out = adapters.scores(models, packed)
    n = packed.candidates.shape[0]
    require(set(out) == POLICY_KEYS, "smoke must probe all policy wiring paths")
    require(all(val.shape == (n,) and native.np.isfinite(val).all() for val in out.values()),
            "invalid candidate logits")
    return out


def same_logits(a, b):
    for arm in sorted(POLICY_KEYS):
        native.np.testing.assert_array_equal(a[arm], b[arm], err_msg=arm)


def invalid_examples(view, cv):
    """Check the packer fails closed on malformed candidate or sender metadata."""
    first = next(i for i,event in enumerate(view.trace) if event is not None)
    old = view.trace[first]
    new = next(s for s in cv.SEATS if s != old.seat)
    wrong_sender = (*view.trace[:first], cv.Event(new, old.cards), *view.trace[first+1:])
    probes = {
        "empty_legal_set": replace(view,candidates=()),
        "duplicated_legal_action": replace(view,candidates=(*view.candidates,view.candidates[-1])),
        "wrong_sender": replace(view,trace=wrong_sender),
        "wrong_window": replace(view,trace=view.trace[1:]),
    }
    names = []
    for name,bad in probes.items():
        try:
            cv.pack(bad)
        except ValueError:
            names.append(name)
        else:
            raise AssertionError("accepted malformed packet: "+name)
    return names


def sequential_pair(cv, models, adapters):
    """Swap two early free leads outside the 32-event window, at a live decision."""
    games = [native.Env(None, WITNESS_SEED) for _ in range(2)]
    starts = [env.reset() for env in games]
    hand = sorted(starts[0].player_hand_cards)
    require(hand == sorted(starts[1].player_hand_cards), "witness initial deck changed")
    j = next(i for i in range(1,len(hand)) if hand[i] != hand[0])
    hand[1],hand[j]=hand[j],hand[1]
    ordered = (hand,[hand[1],hand[0],*hand[2:]])
    for env,ranks in zip(games, ordered):
        for rank in ranks[:13]:
            env.step([rank]); env.step([]); env.step([])
        env.step([ranks[13]])
    a,b = (env.infoset for env in games)
    require(len(a.card_play_action_seq) == len(b.card_play_action_seq) == 40, "witness step drift")
    require(a.card_play_action_seq[:32] != b.card_play_action_seq[:32], "same old history")
    require(a.card_play_action_seq[-32:] == b.card_play_action_seq[-32:], "witness suffix changed")
    aa,bb = (cv.capture(StrictPublic(info)) for info in (a,b))
    require(aa == bb, "old event order leaked into canonical record")
    ap,bp = (check_packed(view,cv) for view in (aa,bb))
    same_packed(ap,bp)
    same_logits(logits(models,ap,adapters),logits(models,bp,adapters))
    require(not native.np.array_equal(native.H(a).observation,native.H(b).observation),
            "native H160 positive control could not distinguish old traces")
    return {"seed": WITNESS_SEED, "step": 40, "seat": aa.seat,
            "native_h160_distinguishes": True,
            "shared_record_and_policy_logits_equal": True,
            "semantic_sha256": cv.fingerprint(aa)}


def run(provider):
    if platform.system() != "Linux":
        raise RuntimeError("Linux cloud CPU worker required; do not run the audit locally")
    native.load()
    import common_view as cv
    import common_actors as adapters

    models = adapters.make_models()
    start = time.perf_counter()
    np = native.np
    counts = Counter()
    digest = hashlib.sha256()
    picked = set()
    chosen = set()
    samples = {}
    malformed = None
    for seed in DEV_SEEDS:
        env = native.Env(None, seed)
        env.reset()
        action_rng = np.random.default_rng(seed+ACTION_RNG_OFFSET)
        step = 0
        while not env.done:
            info = env.infoset
            if info.player_position != "landlord":
                ref,alt,masked = check_views(info,seed,step,cv,counts)
                p0 = cv.ablate(ref,0,deal_seed=seed,next_step=step)
                a,b = check_packed(ref,cv),check_packed(masked,cv)
                z = cv.pack(p0)
                same_packed(a,z)
                hidden = cv.pack(cv.capture(alt)) if alt is not None else None
                if hidden is not None:
                    same_packed(a,hidden)
                require((cv.fingerprint(ref)!=cv.fingerprint(masked)) == (ref!=masked),
                        "semantic digest failed to distinguish an intervention")
                k = f"{seed}/{step}/{ref.seat}"
                digest.update(f"{k}:{cv.fingerprint(ref)}:{cv.fingerprint(masked)}\n".encode())

                # Measure network wiring, not play: take both seats from each
                # deal, plus first examples of distinct informative categories.
                features = {"multi":len(ref.candidates)>1, "long":step>cv.WINDOW,
                            "padded":step<cv.WINDOW, "masked":ref!=masked,
                            "swap":hidden is not None,
                            "visible_pass":any(e is not None and e.cards==() for e in ref.trace)}
                if malformed is None and any(event is not None for event in ref.trace):
                    malformed = invalid_examples(ref, cv)
                new = {name for name,on in features.items() if on and name not in chosen}
                seat_key = (seed,ref.seat)
                if seat_key not in picked or new:
                    picked.add(seat_key); chosen.update(new)
                    v = logits(models,a,adapters)
                    same_logits(v,logits(models,z,adapters))
                    if hidden is not None:
                        same_logits(v,logits(models,hidden,adapters))
                        counts["hidden_swap_logit_decisions"] += 1
                    candidate_masked_logits = logits(models,b,adapters)
                    if ref != masked:
                        for arm in sorted(POLICY_KEYS):
                            counts[f"{arm}_masked_logit_changes"] += int(
                                not np.array_equal(v[arm],candidate_masked_logits[arm]))
                    for name in sorted(new):
                        samples[name] = k
                    counts["logit_probe_decisions"] += 1
            options = sorted(set(tuple(a) for a in info.legal_actions))
            env.step(list(options[int(action_rng.integers(len(options)))]))
            step += 1
    for name in (*native.SEATS[1:],"multi_candidate","over_window","left_padded",
                 "contains_visible_pass","has_masked_payload","masked_passes","masked_plays",
                 "hidden_swaps","hidden_swap_logit_decisions","logit_probe_decisions"):
        require(counts[name]>0,"missing coverage: "+name)
    require(len(picked)==2*len(DEV_SEEDS),"both farmer seats were not visited in each development deal")
    require(malformed is not None, "no malformed-input probes executed")
    witness = sequential_pair(cv,models,adapters)
    return {
        "status":"PASS_SHARED_VIEW_SMOKE",
        "provider":provider,
        "scope":"synthetic fixed-role development games only; no checkpoints, training or scoring runs",
        "device":"cpu", "python":platform.python_version(), "numpy":np.__version__,
        "torch":native.torch.__version__,
        "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=native.ROOT,text=True).strip(),
        "seeds":DEV_SEEDS, "coverage":dict(sorted(counts.items())), "logit_sample_keys":samples,
        "shared_record_sha256":digest.hexdigest(), "order_witness":witness,
        "rejected_malformed_packets":malformed, "frozen_smoke_parameter_counts":adapters.param_counts(models),
        "audit_seconds_excluding_setup":round(time.perf_counter()-start,3),
        "limits":["Production trainers and checkpoint compatibility are not tested.",
                  "Exact equality is within a fixed policy under semantically identical inputs, not across architectures.",
                  "Masking hides an event payload, not deterministic cues still available from legal actions or public aggregates."],
    }


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cloud-provider", choices=("codex","grok"), required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.cloud_provider), indent=2, sort_keys=True))
