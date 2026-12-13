"""DMC-ES-02D v1. Frozen transfer only. Run once via launch.sh in an isolated directory."""
import os,sys,random,json,datetime,multiprocessing as mp
from collections import Counter
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace as NS
from copy import deepcopy
import torch as t
import numpy as np

O=Path('out')
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(b): return sha256(b).hexdigest()
def dump(x): return json.dumps(x,separators=(',',':'),allow_nan=False).encode()
def save(name,x):
    with (O/name).open('xb') as f:
        f.write(dump(x))
        f.flush()
        os.fsync(f.fileno())

from concurrent.futures import ProcessPoolExecutor
import platform
import resource
from time import monotonic
started=monotonic()
assert __debug__
def limit(k): return Path('/sys/fs/cgroup',k).read_text().strip()
save('system.json',dict(platform=platform.system(),kernel=platform.release(),arch=platform.machine(),
    cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
    affinity_cpus=len(os.sched_getaffinity(0)),nproc=resource.getrlimit(resource.RLIMIT_NPROC),
    limits={k:limit(k) for k in ('cpu.max','pids.max','memory.max')},python=sys.version,executable=sys.executable,
    torch=t.__version__,numpy=np.__version__,processes='1 coordinator, 3 fork workers, 1 thread each',
    source_02B_sha256='a3d51f5d2f042d72bbb9a256f2855def8491fc8c2898dfd7f5f1c553783ecd02'))
files={}
for line in (O/'inputs.sha256').read_text().splitlines():
    key,name=line.split()
    assert sha(Path(name).read_bytes())==key
    files[name]=key
assert len(files)==12 and not Path(os.environ['AT_DEC_POS_BID_WEIGHTS']).exists()
sys.path.insert(0,str(Path('doudizhu').resolve()))
t.set_num_threads(1)
t.set_num_interop_threads(1)
assert t.get_num_threads()==t.get_num_interop_threads()==1
assert not os.environ['CUDA_VISIBLE_DEVICES'] and t.version.cuda is None
assert all(os.environ[k+'_NUM_THREADS']=='1' for k in ('OMP','MKL','OPENBLAS'))
from DMC.env.game import GameEnv,bombs
from DMC.env.env import get_obs
from DMC.dmc.models import model_dict_new,model_dict_resnet
P=('landlord','landlord_down','landlord_up')
L=P[0]

deck=[v for v in [*range(3,15),17] for _ in range(4)]+[20,30]
net={}
tar=next(k for k in files if k.endswith('.tar'))
def load(k):
    assert k in files
    return t.load(k,map_location='cpu',weights_only=True)
ck=load(tar)
flags=NS(**ck['flags'])

R='AlphaDou release: DouZero ResNet baseline'
# Do not populate any actor until all six entire state dictionaries match.
def prepare():
    plan=[]
    diagnostics=[]
    for a in ('DMC',R):
        for p in P:
            new=a=='DMC'
            state=ck['model_state_dict'][p] if new else load(p+'.ckpt')
            model=(model_dict_new if new else model_dict_resnet)[p]().cpu()
            ref=model.state_dict()
            assert isinstance(state,dict)
            missing=sorted(set(ref)-set(state))
            extra=sorted(set(state)-set(ref))
            bad=[k for k in ref.keys() & state.keys() if not isinstance(state[k],t.Tensor)
                 or state[k].shape!=ref[k].shape or state[k].dtype!=ref[k].dtype
                 or state[k].device.type!='cpu' or not t.isfinite(state[k]).all()]
            diagnostics.append(dict(actor=a,seat=p,model=type(model).__name__,keys=len(ref),
                missing=missing,unexpected=extra,invalid=sorted(bad)))
            plan.append((a,p,model,state))
    save('compatibility.json',diagnostics)
    if any(v[k] for v in diagnostics for k in ('missing','unexpected','invalid')):
        raise ValueError('state dictionary mismatch before loading; see compatibility.json')
    for a,p,model,state in plan:
        loaded=model.load_state_dict(state,strict=True)
        assert not loaded.missing_keys and not loaded.unexpected_keys
        model.eval().requires_grad_(False)
        assert all(t.equal(w,state[k]) and w.device.type=='cpu' for k,w in model.state_dict().items())
        assert all(not w.requires_grad for w in model.parameters()) and not any(m.training for m in model.modules())
        net[a,p]=model
prepare()
assert len(net)==6
meta=dict(frames=ck['frames'],modules=[getattr(flags,'enable_module_'+i) for i in 'abc'])
del ck
print(utc(),'verified and frozen',len(net),'models',meta,flush=True)
seen=set()
def deals(block,n):
    batch=[]
    hashes=[]
    for i in range(n):
        d=deck.copy()
        random.Random(int(sha(f'dmc-es-02d.v1/{block}/{i}'.encode()),16)).shuffle(d)
        parts=list(map(sorted,(d[:20],d[20:37],d[37:],d[17:20])))
        key=sha(dump(parts))
        assert key not in seen
        seen.add(key)
        hashes.append(key)
        batch.append(dict(zip((*P,'three_landlord_cards'),parts)))
    save(block+'.sha.json',hashes)
    return batch

fields='player_position player_hand_cards legal_actions three_landlord_cards last_move last_move_dict num_cards_left_dict played_cards bomb_num card_play_action_seq'.split()
def visible(info):
    s=NS(**{k:getattr(info,k) for k in fields})
    j=P.index(s.player_position)
    rem=Counter(deck)
    rem.subtract(s.player_hand_cards)
    for p in P: rem.subtract(s.played_cards[p])
    assert min(rem.values())>=0
    s.other_hand_cards=sorted(rem.elements())
    assert len(s.other_hand_cards)==sum(s.num_cards_left_dict[p] for p in P if p!=s.player_position)
    s.all_handcards={p:[] for p in P}
    s.bid_info=np.array([[1,0,0],[0,0,0],[0,0,0],[-1,-1,-1]])[:,[(j-1)%3,j,(j+1)%3]]
    s.multiply_info=[1,0,0]
    return s


RL=np.array([1,.5,1, 1,1,1, 1,5,-4, 1,1,1, 1,1,1],dtype=np.float32)
RF=np.array([1,.2,1, 1,3.5,1, 1,5,4, 1.035,1,.15, 1,2.5,1.2],dtype=np.float32)
order=(L,'landlord_up','landlord_down')
offsets={rank:4*j for j,rank in enumerate([*range(3,15),17])}
offsets.update({20:52,30:53})
def encode(cards):
    row=np.zeros(54,np.int8)
    for rank,n in Counter(cards).items():
        assert 0<n<=(1 if rank>=20 else 4)
        j=offsets[rank]
        row[j:j+n]=1
    return row

def check_z(s,z,acts):
    # Independently encode each row. No environment encoder calls here.
    assert z.shape==(len(acts),40,54) and z.dtype==np.float32
    assert not any(s.all_handcards.values())
    expected=np.zeros((40,54),np.int8)
    used=[]
    for j,(p,base,cap) in enumerate(zip(order,(0,20,37),(20,17,17))):
        remaining=s.num_cards_left_dict[p]
        assert 0<remaining<=cap and remaining+len(s.played_cards[p])==cap
        expected[1,base+remaining-1]=1
        expected[5+j]=encode(s.played_cards[p])
        used.extend(s.played_cards[p])
    assert len(s.player_hand_cards)==s.num_cards_left_dict[s.player_position]
    expected[2]=encode(s.player_hand_cards)
    unseen=list(deck)
    for rank in used+s.player_hand_cards: unseen.remove(rank)
    assert unseen==s.other_hand_cards
    expected[3]=encode(unseen)
    expected[4]=encode(s.three_landlord_cards)
    h=s.card_play_action_seq[-32:]
    expected[8:40-len(h)]=-1
    for j,(_,action) in enumerate(reversed(h),40-len(h)):
        expected[j]=encode(action)
    assert (z[:,1:,:]==expected[None,1:,:]).all(), 'public state row mismatch'
    assert np.array_equal(z[:,0,:],np.stack([encode(move) for move in acts])), 'action row mismatch'

def select(s,a):
    p=s.player_position
    new=a=='DMC'
    acts=[list(i) for i in s.legal_actions]
    k=len(acts)
    o=get_obs(s,'general' if new else 'resnet')
    assert k and o['legal_actions']==acts and o['position']==p
    z=o['z_batch']
    check_z(s,z,acts)
    if new:
        x=o['x_batch']
        assert (x==np.r_[s.bid_info.ravel(),s.multiply_info]).all()
    else:
        x=np.tile(RL if p==L else RF,(k,1))
    assert x.shape==(k,15) and x.dtype==np.float32
    q=net[a,p](t.from_numpy(z),t.from_numpy(x),return_value=True,flags=flags if new else None)['values']
    assert q.shape==(k,1) and t.isfinite(q).all()
    j=int(q[:,0].argmax())
    assert j==int(q[:,0].numpy().argmax()) and 0<=j<k
    return j

class Dummy:
    def act(self,_): return self.action

@t.inference_mode()
def play(arg):
    i,reverse,deal=arg
    assert t.get_num_threads()==t.get_num_interop_threads()==1
    players={p:Dummy() for p in P}
    g=GameEnv(players)
    g.card_play_init(deepcopy(deal))
    # DMC decisions, ResNet decisions, multi-action DMC/ResNet, candidates DMC/ResNet
    counts=[0]*6
    while not g.game_over:
        assert g.step_count<162
        s=visible(g.game_infoset)
        p=s.player_position
        assert p==P[g.step_count%3] and len(s.card_play_action_seq)==g.step_count
        assert Counter(s.three_landlord_cards)==Counter(deal['three_landlord_cards'])-Counter(s.played_cards[L])
        who='DMC' if (p==L)!=reverse else R
        idx=int(who==R)
        n=len(s.legal_actions)
        counts[idx]+=1
        counts[idx+2]+=int(n>1)
        counts[idx+4]+=n
        j=select(s,who)
        act=s.legal_actions[j]
        assert act in g.game_infoset.legal_actions and not (Counter(act)-Counter(s.player_hand_cards))
        players[p].action=act
        taken=g.step()
        assert taken==act and g.card_play_action_seq[-1]==(p,act)
    assert g.get_winner() in (L,'farmer')
    u=1 if g.get_winner()==L else -1
    b=g.bomb_num
    assert b==sum(action in bombs for _,action in g.card_play_action_seq)
    assert g.num_scores=={L:2*u*2**b,'farmer':-u*2**b}
    assert g.player_utility_dict=={L:2*u,'farmer':-u}
    sign=-1 if reverse else 1
    assert counts[0]+counts[1]==g.step_count and 0<=b<=14
    return [i,int(reverse),u,b,g.step_count,sign*u,sign*g.num_scores[L],*counts]

def main():
    lock=dict(choice='base',source='02C lock as specified in 02D',model=files[tar],opponent=R,
              optimization=False,utc=utc(),bootstrap_seed=240216,draws=5000,deals=256)
    save('lock.json',lock)
    digest=sha((O/'lock.json').read_bytes())
    print(utc(),'lock',digest,flush=True)
    batch=deals('check',256)
    assert len(seen)==256
    jobs=[(i,r,deal) for i,deal in enumerate(batch) for r in (False,True)]
    assert len(jobs)==512
    with (O/'check.jsonl').open('xb') as f, ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('fork')) as pool:
        # Bounded submission, one job per game, no retries.
        for j in range(0,512,16):
            for off,row in enumerate(pool.map(play,jobs[j:j+16],chunksize=1)):
                assert row[:2]==[(j+off)//2,(j+off)%2]
                f.write(dump(row)+b'\n')
                f.flush()
            if (j+16)%64==0: print(utc(),j+16,'of 512',round(monotonic()-started,2),'s',flush=True)
    assert sha((O/'lock.json').read_bytes())==digest
    print(utc(),'completed 512 games',flush=True)

if __name__=='__main__': main()
