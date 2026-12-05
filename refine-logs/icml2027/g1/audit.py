"""Cloud CPU, generated development hands only. No checkpoints, training or score evaluation."""
import argparse
from collections import Counter
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEED = 261205701  # dedicated development inputs; no evaluation manifests
SEATS = ("landlord", "landlord_up", "landlord_down")
CYCLE = ("landlord", "landlord_down", "landlord_up")


def load():
    global np, torch, get_obs, Env, H, E, BEL, D
    if platform.system() != "Linux":
        raise RuntimeError("This audit is for the designated cloud Linux CPU only.")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", AT_DEC_POS_BID_WEIGHTS="/dev/null/unused")
    # Fixed-role games never bid. Do not discover/load weights even if checkout has them.
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sys.path[:0] = [str(ROOT), str(ROOT/"doudizhu"), str(HERE.parent/"belief"),
                    str(HERE.parent/"m0_doudizhu")]
    # The package __init__ eagerly imports trainers and old evaluators. Register
    # package paths only (under both canonical import spellings); leaf modules
    # below are the unmodified source encoders. No training/evaluation is imported.
    from importlib import import_module
    pdir = ROOT/"rebuttal_experiments/doudizhu/rebuttal_maddpg"
    full = "rebuttal_experiments.doudizhu.rebuttal_maddpg"
    pkg = ModuleType(full)
    pkg.__path__ = [str(pdir)]
    sys.modules[full] = sys.modules["rebuttal_maddpg"] = pkg
    E = import_module(full+".encoding")
    sys.modules["rebuttal_maddpg.encoding"] = E
    Env = import_module(full+".environment").FixedRoleFarmerEnv
    from DMC.env.env import get_obs
    import belief_actor as BEL
    import dmc_legal_view as D
    H = lambda info, **kw: E.encode_actor_view(info, variant="H", history_length=160, **kw)


def eq(a, b, msg):
    if not np.array_equal(a, b):
        raise AssertionError(msg)


def same_view(a, b):
    eq(a.observation, b.observation, "actor snapshot/history mismatch")
    eq(a.candidates, b.candidates, "actor candidate cards mismatch")
    if a.legal_actions != b.legal_actions:
        raise AssertionError("actor candidate ordering mismatch")


def fingerprint(*a):
    sha = hashlib.sha256()
    for x in a:
        x = np.ascontiguousarray(x)
        sha.update(str((x.shape, x.dtype.str)).encode()+b"\0"+x.tobytes())
    return sha.hexdigest()


def hidden_swap(info):
    other = E.teammate_position(info.player_position)
    hh = {k: list(cards) for k, cards in info.all_handcards.items()}
    available = Counter(hh["landlord"]) - Counter(info.three_landlord_cards)
    pair = next(((u, v) for u in hh[other] for v in available if u != v), None)
    if pair is None:
        return None
    u, v = pair
    hh[other].remove(u); hh[other].append(v)
    hh["landlord"].remove(v); hh["landlord"].append(u)
    out = copy(info)
    out.all_handcards = {k: sorted(x) for k, x in hh.items()}
    out.other_hand_cards = sorted(hh[other] + hh["landlord"])
    return out


def state(info, seed, t, counts, samples, digest):
    seat = info.player_position
    h = H(info)
    hb = BEL.legal_view(info)
    same_view(h, hb)
    public = D.public_projection(info)
    d = D.encode_public(public)
    raw = get_obs(info)
    for k in ("x_batch","z_batch"):
        eq(d[k], raw[k], "native vs restricted DMC: "+k)
    if tuple(map(tuple, d["legal_actions"])) != h.legal_actions:
        raise AssertionError("DMC / H candidate order")
    z = d["z_batch"][0]
    eq(h.candidates, d["z_batch"][:,0,:], "candidate payloads")
    cards = h.observation[:7*54].reshape(7,54)
    eq(cards[[0,1,2,4,5,6]], z[[2,3,4,5,6,7]], "own/unseen/bottom/public played")
    numbers = h.observation[378:381] * np.array([20,17,17])
    sizes = [int(np.dot(a, np.arange(1,len(a)+1))) for a in np.split(z[1],[20,37])]
    eq(np.rint(numbers).astype(int), sizes, "remaining per seat")
    eq(cards[3], E.cards_to_array(info.last_move), "H snapshot last move")
    eq(np.rint(h.observation[381]*15), min(info.bomb_num,15), "H snapshot bombs")
    eq(h.observation[382:384], [int(seat==s) for s in SEATS[1:]], "H own seat")
    eq(d["x_batch"][0], [0]*12+[1,0,0], "fixed-role bidding/multiplier constants")
    length = len(info.card_play_action_seq)
    if length != t:
        raise AssertionError("state from wrong step")
    n = min(length,32)
    hr = h.observation[384:].reshape(160,57)
    dr = z[8:]
    eq(dr[:32-n], np.full((32-n,54),-1), "DMC padding")
    eq(hr[:160-min(length,160)], np.zeros((160-min(length,160),57)), "H padding")
    for j,(who,move) in enumerate(info.card_play_action_seq[-n:] if n else ()):
        hrow = hr[160-n+j]
        idx = 31-j
        eq(hrow[3:], dr[idx], "matched overlapping action")
        eq(hrow[3:], E.cards_to_array(move), "shared decoded action")
        if (who != SEATS[int(np.argmax(hrow[:3]))] or
                who != CYCLE[(CYCLE.index(seat)-(n-j))%3]):
            raise AssertionError("sender-relative-order mismatch")
        counts["overlapping_pass_events" if not move else "overlapping_nonpass_events"]+=1
    zero = E.TraceInterventionSpec(probability=0.0)
    same_view(h, H(info, deal_seed=seed, trace_intervention=zero))
    eq(d["z_batch"], D.encode_public(public, erase=zero, deal_seed=seed)["z_batch"], "DMC p=0")
    full = E.TraceInterventionSpec(probability=1.)
    hh = H(info, deal_seed=seed, trace_intervention=full)
    dd = D.encode_public(public, erase=full, deal_seed=seed)
    eq(hh.observation[:384],h.observation[:384],"H erasure touched snapshot")
    eq(hh.candidates,h.candidates,"H erasure touched candidates")
    eq(dd["x_batch"],d["x_batch"],"DMC erasure touched fixed role")
    eq(dd["z_batch"][:,:8],d["z_batch"][:,:8],"DMC erasure touched snapshot or candidates")
    mask = [x[0]==E.teammate_position(seat) for x in info.card_play_action_seq[-n:]] if n else []
    flags = [False]*(32-n) + list(reversed(mask))
    expected = d["z_batch"][:,8:].copy()
    expected[:,np.asarray(flags,dtype=bool)] = -1
    eq(dd["z_batch"][:,8:],expected,"DMC targeted erasure")
    expected_h = hr.copy()
    for j,(who,_) in enumerate(reversed(info.card_play_action_seq[-160:])):
        if who == E.teammate_position(seat):
            expected_h[-1-j] = 0
    eq(hh.observation[384:].reshape(160,57),expected_h,"H targeted erasure")
    alt = hidden_swap(info)
    if alt is not None:
        same_view(h,H(alt)); same_view(hb,BEL.legal_view(alt))
        raw_alt = get_obs(alt)
        for k in ("x_batch","z_batch"):
            eq(d[k],raw_alt[k],"hidden repartition affected DMC "+k)
        if np.array_equal(raw["coord_target"],raw_alt["coord_target"]):
            raise AssertionError("mutation did not alter known positive control")
        counts["hidden_swaps_positive_control"]+=1
    counts[seat]+=1
    counts["multi_candidate"]+=len(h.candidates)>1
    counts["over_window32"]+=int(length>32)
    digests = [fingerprint(h.observation,h.candidates),fingerprint(hb.observation,hb.candidates),
               fingerprint(d["x_batch"],d["z_batch"])]
    key = f"{seed}/{t}/{seat}"; digest.update((key+":"+":".join(digests)+"\n").encode())
    if seat not in samples or (length>32 and "long" not in samples):
        samples[seat if seat not in samples else "long"] = dict(key=key,h=digests[0],belief=digests[1],dmc=digests[2])


def witness():
    # Two legal branches of *one* generated deal: exchange the landlord's first
    # two free leads, pass twice after each one, then follow identical moves.
    # Histories differ only in two old cards. Neither terminal rewards nor an
    # oracle/checkpoint are used. Multisets/public features later coincide.
    a,b = (Env(None,SEED+99) for _ in range(2))
    ia,ib = a.reset(),b.reset()
    eq(ia.player_hand_cards,ib.player_hand_cards,"paired witness initial hand")
    cards = sorted(ia.player_hand_cards)
    j=next(j for j in range(1,len(cards)) if cards[j]!=cards[0])
    cards[1],cards[j]=cards[j],cards[1]
    for e,order in [(a,cards),(b,[cards[1],cards[0],*cards[2:]])]:
        for rank in order[:13]:
            e.step([rank]);e.step([]);e.step([])
        e.step([order[13]])
    i0,i1=a.infoset,b.infoset
    h0,h1=H(i0),H(i1)
    d0,d1=get_obs(i0),get_obs(i1)
    if not (i0.player_position == i1.player_position and h0.legal_actions == h1.legal_actions):
        raise AssertionError("misaligned witness")
    for k in ("x_batch","z_batch"): eq(d0[k],d1[k],"DMC witness collision "+k)
    eq(h0.observation[:384],h1.observation[:384],"H witness static fields")
    if np.array_equal(h0.observation,h1.observation): raise AssertionError("H failed to distinguish witness")
    same_view(h0,BEL.legal_view(i0)); same_view(h1,BEL.legal_view(i1))
    return dict(seed=SEED+99,step=len(i0.card_play_action_seq),seat=i0.player_position,
                different_full_traces=True, h=[fingerprint(x.observation,x.candidates) for x in (h0,h1)],
                dmc=[fingerprint(x["x_batch"],x["z_batch"]) for x in (d0,d1)],
                receiver="current stateless deployed tensor, not an agent retaining previous tensors")


def run(provider):
    load()
    counts,samples,digest=Counter(),{},hashlib.sha256()
    seeds=list(range(SEED,SEED+16))
    for seed in seeds:
        e = Env(None,seed)
        e.reset()
        rng=np.random.default_rng(seed+530000)
        t=0
        while not e.done:
            info=e.infoset
            if info.player_position != "landlord":
                state(info,seed,t,counts,samples,digest)
            # Identical traversal under all arms: choose from sorted legal moves
            # by a fixed RNG, never from a model, never read the case's result.
            moves=sorted(map(tuple,info.legal_actions))
            e.step(list(moves[int(rng.integers(len(moves)))])); t+=1
    for key in (*SEATS[1:],"multi_candidate","over_window32","overlapping_pass_events","hidden_swaps_positive_control"):
        if not counts[key]: raise AssertionError("no coverage: "+key)
    return dict(audit_status="completed",native_G1="NO_GO",provider_label=provider,device="cpu",
                split="generated-dev-only",seeds=seeds,counters=dict(counts),samples=samples,
                decisions_sha256=digest.hexdigest(),paired_collision=witness(),
                findings=["H and belief's native legal input is identical on tested decisions.",
                          "Common 32-event payloads match after reordering. Given acting seat and fixed cycle, sender agrees.",
                          "The H160/belief tensor distinguishes two attainable states with identical native DMC actor tensors.",
                          "Fixed-role bid channels are constant; absence of an explicit feature is not by itself absence of information.",
                          "Only model inputs audited; no policy performance, trained weights or claim about arbitrary recurrent policies."],
                software=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__),
                code_revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cloud-provider",choices=("grok","codex"),required=True)
    args=p.parse_args()
    try:
        result=run(args.cloud_provider)
    except Exception as e:
        print(json.dumps(dict(audit_status="error",native_G1="UNVERIFIED",type=type(e).__name__,message=str(e))),flush=True)
        raise
    print(json.dumps(result,indent=2,sort_keys=True))
