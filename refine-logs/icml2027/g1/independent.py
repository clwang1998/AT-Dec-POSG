"""Cloud-only G1 cross-check. Never opens archived deals, checkpoints or other results."""
import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
SEATS = ("landlord", "landlord_up", "landlord_down")
TURN = ("landlord", "landlord_down", "landlord_up")
RANKS = (*range(3, 15), 17, 20, 30)
DEV_SEEDS = list(range(261205701, 261205717))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    # Use namespace packages to avoid executing the production training __init__.
    sys.path.insert(0, str(ROOT / "doudizhu"))
    sys.path.insert(0, str(ROOT / "refine-logs/icml2027/belief"))
    for name, path in [("rebuttal_experiments", "rebuttal_experiments"),
                       ("rebuttal_experiments.doudizhu", "rebuttal_experiments/doudizhu"),
                       ("rebuttal_experiments.doudizhu.rebuttal_maddpg", "rebuttal_experiments/doudizhu/rebuttal_maddpg")]:
        mod = types.ModuleType(name)
        mod.__path__ = [str(ROOT / path)]
        sys.modules[name] = mod
    p = "rebuttal_experiments.doudizhu.rebuttal_maddpg."
    import numpy as np
    import torch
    from DMC.env.env import get_obs
    from belief_actor import legal_view
    return (np, torch, importlib.import_module(p+"environment").FixedRoleFarmerEnv,
            importlib.import_module(p+"encoding").encode_actor_view, get_obs, legal_view)


def code(cards):
    """Independent from either actor encoder: one thermometer per rank."""
    counts = Counter(cards)
    require(all(c in RANKS and 0 < n <= (4 if c < 20 else 1) for c,n in counts.items()), "card multiset")
    return [int(counts[rank] > i) for rank in RANKS for i in range(4 if rank < 20 else 1)]


def verify(info, history, h, b, d, np):
    # history comes from separately tracking actions passed to step(), not from the view.
    np.testing.assert_array_equal(h.observation, b.observation)
    np.testing.assert_array_equal(h.candidates, b.candidates)
    own = info.player_hand_cards
    played = {p: [c for seat, act in history if seat == p for c in act] for p in SEATS}
    deck = Counter({c:(4 if c<20 else 1) for c in RANKS})
    deck.subtract(own)
    for p in SEATS:
        deck.subtract(played[p])
    require(min(deck.values()) >= 0, "card accounting")
    common = [own, list(deck.elements()), info.three_landlord_cards]
    left = [n-len(played[p]) for p,n in zip(SEATS,(20,17,17))]
    require(left[SEATS.index(info.player_position)] == len(own), "hand size")
    candidate_rows = np.array([code(a) for a in info.legal_actions])
    require(tuple(map(tuple, info.legal_actions)) == h.legal_actions == b.legal_actions == tuple(map(tuple,d['legal_actions'])), "legal order")
    np.testing.assert_array_equal(candidate_rows,h.candidates)
    z = d["z_batch"]
    np.testing.assert_array_equal(candidate_rows,z[:,0])
    nh = np.zeros((160,57), dtype=np.int8)
    nd = np.full((32,54), -1, dtype=np.int8)
    for i,(p,a) in enumerate(reversed(history[-160:]),1):
        nh[-i,SEATS.index(p)] = 1
        nh[-i,3:] = code(a)
    for i,(_,a) in enumerate(reversed(history[-32:])):
        nd[max(0,32-len(history))+i] = code(a)
    snapshot = [v for a in [*common,info.last_move,*played.values()] for v in code(a)]
    snapshot += [n/k for n,k in zip(left,(20,17,17))]
    snapshot += [min(info.bomb_num,15)/15, int(info.player_position==SEATS[1]), int(info.player_position==SEATS[2])]
    expected_h = np.concatenate((np.asarray(snapshot,dtype=np.float32),nh.ravel()))
    np.testing.assert_array_equal(expected_h,h.observation)
    count_bits = [int(i+1==n) for n,k in zip(left,(20,17,17)) for i in range(k)]
    expected_shared = np.vstack((count_bits, *(code(a) for a in [*common,*played.values()]), nd))
    np.testing.assert_array_equal(z[:,1:],np.broadcast_to(expected_shared,z[:,1:].shape))
    x = d["x_batch"]
    np.testing.assert_array_equal(x,np.broadcast_to([0]*12+[1,0,0],(len(candidate_rows),15)))


def fingerprint(np, *buffers):
    out = hashlib.sha256()
    for buffer in buffers:
        buf = np.ascontiguousarray(buffer)
        out.update(str((buf.shape,buf.dtype.str)).encode()+b"\0"+buf.tobytes())
    return out.hexdigest()


def collision(Env, encode_h, belief, get_obs, np):
    seeds = [DEV_SEEDS[0]+99]*2
    views = []
    for reverse, seed in enumerate(seeds):
        game = Env(None,seed)
        first = game.reset()
        hand = sorted(first.player_hand_cards)
        distinct = next(i for i in range(1,len(hand)) if hand[i]!=hand[0])
        hand[1],hand[distinct] = hand[distinct],hand[1]
        if reverse:
            hand[0],hand[1] = hand[1],hand[0]
        history = []
        for card in hand[:14]:
            move = [card]
            for action in ([move,[],[]] if len(history)<39 else [move]):
                history.append((game.acting_position,tuple(action)))
                game.step(action)
        require(len(history)==40 and game.acting_position==TURN[1], "collision alignment")
        i = game.infoset
        h = encode_h(i,variant="H",history_length=160)
        b = belief(i)
        d = get_obs(i)
        verify(i,history,h,b,d,np)
        views.append((h.observation,h.legal_actions,d['x_batch'],d['z_batch']))
    a,b = views
    require(a[1]==b[1] and not np.array_equal(a[0],b[0]), "H must distinguish old-order swap")
    np.testing.assert_array_equal(a[0][:-160*57],b[0][:-160*57])
    np.testing.assert_array_equal(a[2],b[2])
    np.testing.assert_array_equal(a[3],b[3])
    return {"dev_seed":seeds[0],"step":40,"dmc_collision":True,"h_and_belief_discriminate":True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cloud-cpu", action="store_true", required=True)
    args = ap.parse_args()
    require(args.cloud_cpu and platform.system()=="Linux", "Linux cloud CPU only")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["AT_DEC_POS_BID_WEIGHTS"] = "/dev/null/no-bid-weights"
    np,torch,Env,encode_h,get_obs,belief = load()
    torch.set_num_threads(1)
    count = Counter()
    transcript = hashlib.sha256()
    paired = hashlib.sha256()
    for seed in DEV_SEEDS:
        env = Env(None, seed)
        env.reset()
        rng = np.random.default_rng(seed+530000)
        history = []
        while not env.done:
            p = env.acting_position
            info = env.infoset
            require(TURN[len(history)%3] == p, "turn rotation")
            if p in SEATS[1:]:
                h = encode_h(info, variant="H", history_length=160)
                b, d = belief(info), get_obs(info)
                verify(info, history, h, b, d, np)
                fp = [fingerprint(np,h.observation,h.candidates),fingerprint(np,b.observation,b.candidates),
                      fingerprint(np,d['x_batch'],d['z_batch'])]
                paired.update((f"{seed}/{len(history)}/{p}:"+":".join(fp)+"\n").encode())
                count[p] += 1
                count["multi"] += int(len(info.legal_actions)>1)
                count["long"] += int(len(history)>32)
                count["padding"] += int(len(history)<32)
                count["pass_in_suffix"] += int(any(not a for _,a in history[-32:]))
            opts = sorted(map(tuple,info.legal_actions))
            move = opts[int(rng.integers(len(opts)))]
            transcript.update(json.dumps([seed,len(history),p,list(move)], separators=(",",":")).encode()+b"\n")
            history.append((p,tuple(move)))
            env.step(list(move))
    require(all(count[k] for k in (*SEATS[1:],"long","padding","pass_in_suffix","multi")), "insufficient witness coverage")
    print(json.dumps({"verifier":"independent-positional-oracle-v1","status":"PASS_ORACLE_ONLY",
                      "device":"cpu","torch":str(torch.__version__),"numpy":np.__version__,
                      "dev_seeds":DEV_SEEDS,"counts":count,"transcript_sha256":transcript.hexdigest(),
                      "paired_native_tensor_sha256":paired.hexdigest(),
                      "reachable_pair":collision(Env,encode_h,belief,get_obs,np),
                      "claim":"Both native encodings match their different contracts; this is not evidence of all-history equivalence."},sort_keys=True))


if __name__ == "__main__":
    main()
