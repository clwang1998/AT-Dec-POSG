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
def raw(x): return x.detach().numpy().astype('<f4',copy=False).tobytes()
def unit(x): return x/x.norm() if x.norm()>0 else t.zeros_like(x)

files={}
for line in (O/'inputs.sha256').read_text().splitlines():
    key,name=line.split()
    assert sha(Path(name).read_bytes())==key
    files[name]=key
assert len(files)==15 and not Path(os.environ['AT_DEC_POS_BID_WEIGHTS']).exists()
sys.path.insert(0,str(Path('doudizhu').resolve()))
t.set_num_threads(1)
t.set_num_interop_threads(1)
assert t.get_num_threads()==t.get_num_interop_threads()==1
assert not os.environ['CUDA_VISIBLE_DEVICES'] and t.version.cuda is None
assert all(os.environ[k+'_NUM_THREADS']=='1' for k in ('OMP','MKL','OPENBLAS'))
from DMC.env.game import GameEnv,bombs
from DMC.env.env import get_obs,_cards2array
from DMC.dmc.models import model_dict_new,model_dict
P=('landlord','landlord_down','landlord_up')
L=P[0]
opp=('WP','ADP')
arms=('A','B','C')
deck=[v for v in [*range(3,15),17] for _ in range(4)]+[20,30]
net={}
tar=next(k for k in files if k.endswith('.tar'))
def load(k):
    assert k in files
    return t.load(k,map_location='cpu',weights_only=True)
ck=load(tar)
flags=NS(**ck['flags'])
for a in ('DMC',*opp):
    for p in P:
        new=a=='DMC'
        state=ck['model_state_dict'][p] if new else load(f'doudizhu/baselines/douzero_{a}/{p}.ckpt')
        model=(model_dict_new if new else model_dict)[p]().cpu()
        model.load_state_dict(state,strict=True)
        model.eval().requires_grad_(False)
        assert all(t.isfinite(w).all() and w.device.type=='cpu' for w in model.state_dict().values())
        assert all(not w.requires_grad for w in model.parameters())
        net[a,p]=model
meta=dict(frames=ck['frames'],modules=[getattr(flags,'enable_module_'+i) for i in 'abc'])
del ck,state
hook=[]
head=net['DMC',L].value_head
assert head.weight.shape==(1,384)
head.register_forward_pre_hook(lambda mod,args: hook.append(args[0]))
zero=t.zeros(10)
seen=set()
def deals(block,n):
    batch=[]
    hashes=[]
    for i in range(n):
        d=deck.copy()
        random.Random(int(sha(f'dmc-es-02c.v2/{block}/{i}'.encode()),16)).shuffle(d)
        parts=list(map(sorted,(d[:20],d[20:37],d[37:],d[17:20])))
        key=sha(dump(parts))
        assert key not in seen
        seen.add(key)
        hashes.append(key)
        batch.append(dict(zip((*P,'three_landlord_cards'),parts)))
    (O/(block+'.sha32')).write_bytes(bytes.fromhex(''.join(hashes)))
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

def score(s,a):
    p=s.player_position
    new=a=='DMC'
    acts=[list(i) for i in s.legal_actions]
    k=len(acts)
    o=get_obs(s,'general' if new else False)
    assert k and o['legal_actions']==acts and o['position']==p
    z,x=o['z_batch'],o['x_batch']
    assert z.shape==((k,40,54) if new else (k,5,162))
    assert x.shape==(k,15 if new else (373 if p==L else 484))
    assert np.array_equal(z[:,0] if new else x[:,-54:],np.stack([_cards2array(i) for i in acts]))
    q=net[a,p](t.from_numpy(z),t.from_numpy(x),return_value=True,flags=flags if new else None)['values']
    assert q.shape==(k,1) and t.isfinite(q).all()
    return q[:,0]


samples=[]
branches=(slice(0,256),slice(256,384))
U={}
scales=t.zeros(8)
m=0.
def projection(h,b,k):
    return t.stack([(h[:,sl]-h[b,sl])@U[4*k+2*i+j]
                    for i in range(2) for j,sl in enumerate(branches)],1)

def features(h,b,k,R):
    F=t.zeros(len(h),10)
    cols=slice(4*k,4*k+4)
    if U:
        scale=scales[cols]
        F[:,cols]=t.where(scale>0,projection(h,b,k)/scale.masked_fill(scale==0,1),0).clamp(-2,2)
    F[:,8:]=R-R[b]
    F*=m
    assert not F[b].any() and t.isfinite(F).all()
    return F

def select(s,a,d,guide):
    q=score(s,a)
    b=int(q.argmax())
    if a!='DMC' or s.player_position!=L: return b,0,0
    assert len(hook)==1
    h=hook.pop()
    assert h.shape==(len(q),384) and t.isfinite(h).all()
    k=int(min(s.num_cards_left_dict[p] for p in P[1:])<=2)
    R=t.tensor([[int(x in bombs),int(k and not x)] for x in s.legal_actions],dtype=t.float32)
    F=features(h,b,k,R)
    test=q+F@zero
    assert t.equal(test,q) and int(test.argmax())==b
    multi=int(len(q)>1)
    if guide and multi:
        advice=[int(score(s,o).argmax()) for o in opp]
        samples.append((q,h,b,k,R,advice))
    y=q+F@d
    assert t.isfinite(y).all()
    j=int(y.argmax())
    return j,multi,int(j!=b)


class Dummy:
    def act(self,_): return self.action

@t.inference_mode()
def play(arg):
    deal,a,d,reverse,guide=arg
    d=t.from_numpy(d)
    players={p:Dummy() for p in P}
    g=GameEnv(players)
    g.card_play_init(deepcopy(deal))
    checks=multi=changes=0
    while not g.game_over:
        assert g.step_count<162
        s=visible(g.game_infoset)
        p=s.player_position
        who='DMC' if (p==L)!=reverse else a
        checks+=int(who=='DMC' and p==L)
        j,valid,change=select(s,who,d,guide)
        multi+=valid
        changes+=change
        act=s.legal_actions[j]
        assert act in g.game_infoset.legal_actions
        players[p].action=act
        taken=g.step()
        assert taken==act
    u=1 if g.get_winner()==L else -1
    b=g.bomb_num
    assert b==sum(action in bombs for _,action in g.card_play_action_seq)
    assert g.num_scores=={L:2*u*2**b,'farmer':-u*2**b}
    assert g.player_utility_dict=={L:2*u,'farmer':-u}
    return [u,b,g.step_count,checks,multi,changes]

def stage(name,n,policies,pool=None):
    print(utc(),'generating',name,flush=True)
    batch=deals(name,n)
    rows={p:{a:[] for a in opp} for p in policies}
    keys=[(p,a,i) for p in policies for a in opp for i in range(n)]
    jobs=[(batch[i],a,policies[p].numpy(),p=='reverse',name=='guide') for p,a,i in keys]
    results=pool.imap(play,jobs,chunksize=1) if pool else map(play,jobs)
    with (O/(name+'.u8')).open('xb') as f:
        for count,((p,a,i),row) in enumerate(zip(keys,results,strict=True),1):
            if count%512==0: print(utc(),name,count,'of',len(keys),flush=True)
            f.write(bytes([(row[0]+1)//2,*row[1:]]))
            f.flush()
            rows[p][a].append(row)
    print(utc(),name,len(keys),flush=True)
    details={}
    for p in rows:
        details[p]={}
        for a,v in rows[p].items():
            details[p][a]=dict(n=n,wins=sum(r[0]>0 for r in v),ADPsum=sum(map(adp,v)),
                landlord_big_losses=sum(adp(r)<=-8 for r in v),zero=sum(r[3] for r in v),
                multi=sum(r[4] for r in v),changes=sum(r[5] for r in v))
    save(name+'.stats.json',dict(n=n,policies=list(rows),opponents=opp,stats=details))
    return rows
def adp(r): return r[0]*2**(1+r[1])
def fitness(rows):
    return float(np.mean([0.5*(r[0]>0)+max(-8,min(8,adp(r)))/16 for a in opp for r in rows[a]]))
def pair(x,y):
    assert len(x)==len(y)>0
    n=len(x)
    win=sum(u>0 for u,v in x)
    gain=sum(i[0]>j[0] for i,j in zip(x,y))
    loss=sum(i[0]<j[0] for i,j in zip(x,y))
    total=sum(i[1] for i in x)
    delta=total-sum(j[1] for j in y)
    return dict(n=n,WP=win/n,ADP=total/n,gain=gain,loss=loss,net=gain-loss,dWP=(gain-loss)/n,dADP=delta/n,sumDelta=delta)
def stats(rows,p):
    res={}
    for which in (*opp,'both'):
        def part(key,sign):
            return [(sign*r[0],sign*adp(r)) for a in opp if which in (a,'both') for r in rows[key][a]]
        x,y=part(p,1),part('base',1)
        obj={'L':pair(x,y)}
        if 'reverse' in rows:
            z=part('reverse',-1)
            obj.update(F=pair(z,z),equal=pair(x+z,y+z))
        res[which]=obj
    return res


def calibrate():
    global m
    gaps=[float(q[b]-q.topk(2).values[1]) for q,h,b,k,R,adv in samples]
    m=float(np.median([v for v in gaps if v>0]))
    assert m>0 and np.isfinite(m)
    detail=[]
    for k in range(2):
        group=[s for s in samples if s[3]==k]
        for i,o in enumerate(opp):
            for j,sl in enumerate(branches):
                col=4*k+2*i+j
                dis=[unit(h[a[i],sl]-h[b,sl]) for q,h,b,_,R,a in group if a[i]!=b]
                u=unit(t.stack(dis).mean(0)) if dis else t.zeros(sl.stop-sl.start)
                U[col]=u
                detail.append(dict(k=k,teacher=o,branch=['play','belief'][j],n=len(group),
                    disagree=len(dis),zero=bool(u.norm()==0)))
        if group:
            peaks=t.stack([projection(h,b,k).abs().amax(0) for q,h,b,_,R,a in group])
            scales[4*k:4*k+4]=t.from_numpy(np.median(peaks.numpy(),axis=0))
    assert t.isfinite(scales).all() and (scales>=0).all()
    (O/'directions.f32').write_bytes(raw(t.cat(list(U.values()))))
    bank=[]
    for q,h,b,k,R,_ in samples:
        F=features(h,b,k,R)
        assert t.equal(q,q+F@zero) and int((q+F@zero).argmax())==b
        bank.append((q,F,b))
    samples.clear()
    return bank,dict(model=files[tar],archive=meta,m=m,multi=len(gaps),
        positive=sum(v>0 for v in gaps),columns=detail,scales=scales.tolist(),
        disabled=(scales==0).tolist(),direction_sha=sha((O/'directions.f32').read_bytes()))

def swaps(bank,d):
    return sum(int((q+F@d).argmax())!=b for q,F,b in bank)

def draw(bank,info):
    noise=t.randn(4,10,generator=t.Generator(device='cpu').manual_seed(240214))
    grid=[1/16,1/8,1/4,1/2,1,2]
    info.update(seed=240214,noise=noise.tolist(),grid=grid,grid_counts={})
    candidates={}
    for a in arms:
        for i,x in enumerate(noise):
            w=x.clone()
            if a=='A': w[8:]=0
            if a=='B': w[:8]=0
            w=unit(w)
            counts=[[swaps(bank,w*g),swaps(bank,-w*g)] for g in grid]
            # Compare integer numerators, retaining the smaller scale on exact ties.
            ix=min(range(6),key=lambda j:abs(10*sum(counts[j])-len(bank)))
            key=a+str(i)
            info['grid_counts'][key]=dict(plus_minus=counts,scale=grid[ix],
                rates=[c/len(bank) for c in counts[ix]],mean=sum(counts[ix])/(2*len(bank)))
            candidates[key+'+']=w*grid[ix]
            candidates[key+'-']=-candidates[key+'+']
    return candidates

def update(candidates,search,bank):
    proposals={'base':zero}
    log={}
    for arm in arms:
        ids=[k for k in candidates if k.startswith(arm)]
        assert len(ids)==8
        f=np.array([fitness(search[k]) for k in ids])
        z=(f-f.mean())/f.std() if f.std()>0 else np.zeros(8)
        d=(t.stack([candidates[k] for k in ids]).double()*t.from_numpy(z)[:,None]).mean(0).float()
        assert t.isfinite(d).all()
        counts=[swaps(bank,d)]
        while counts[-1]*100>8*len(bank) and len(counts)<=12:
            d=d/2
            counts.append(swaps(bank,d))
        reset=counts[-1]*100>8*len(bank)
        proposals[arm]=zero if reset else d
        log[arm]=dict(ids=ids,fitness=f.tolist(),z=z.tolist(),change_counts=counts,
                      halvings=len(counts)-1,reset=reset,rate=0 if reset else counts[-1]/len(bank))
    return proposals,log

def gate_lock(proposals,gate):
    gs={p:stats(gate,p) for p in proposals}
    passing={}
    for a in arms:
        passing[a]=(all(gs[a][o]['L']['net']>=0 and gs[a][o]['L']['sumDelta']>=0 for o in opp)
                    and gs[a]['both']['L']['net']>0)
    def rank(a):
        d=gs[a]['both']['L']
        return d['net'],d['sumDelta'],-arms.index(a)
    choice=max((a for a in arms if passing[a]),key=rank,default='base')
    lock=dict(utc=utc(),choice=choice,passing=passing,gate=gs,
              proposal_sha=sha((O/'proposals.json').read_bytes()))
    save('lock.json',lock)
    digest=sha((O/'lock.json').read_bytes())
    save('lock_hash.json',dict(sha256=digest,utc=utc()))
    print(utc(),'locked',choice,digest,flush=True)
    return choice,digest

def bootstrap(rows,choice):
    idx=np.random.default_rng(240215).integers(0,256,(5000,256))
    def diff(o):
        return np.array([[(x[0]-y[0])/2,adp(x)-adp(y)] for x,y in zip(rows[choice][o],rows['base'][o])])
    values={a:diff(a) for a in opp}
    values['both']=(values['WP']+values['ADP'])/2
    intervals={}
    for o,v in values.items():
        samples=v[idx].mean(axis=1)
        intervals[o]={}
        for side,w in [('L',1),('F',0),('equal',0.5)]:
            lo,hi=np.percentile(samples*w,[2.5,97.5],axis=0)
            intervals[o][side]=dict(dWP=[float(lo[0]),float(hi[0])],dADP=[float(lo[1]),float(hi[1])])
    return dict(unit='check deal ID, same resampled indices for opponents and roles',
        seed=240215,draws=5000,identity=choice=='base',percentile95=intervals)

@t.inference_mode()
def main():
    print(utc(),'DMC-ES-02C v2',files[tar],flush=True)
    stage('guide',32,{'base':zero})
    bank,info=calibrate()
    candidates=draw(bank,info)
    save('guide.json',info)
    binding=sha(dump(files)+dump(info)+Path(__file__).read_bytes()).encode()
    def identified(ps):
        return {p:dict(theta=v.tolist(),policy_sha256=sha(binding+raw(v))) for p,v in ps.items()}
    save('candidates.json',identified(candidates))
    with mp.get_context('fork').Pool(3) as pool:
        search=stage('search',64,candidates,pool)
        proposals,log=update(candidates,search,bank)
        save('proposals.json',dict(updates=log,policies=identified(proposals)))
        gate=stage('gate',96,proposals,pool)
        choice,digest=gate_lock(proposals,gate)
        check=stage('check',256,dict(**proposals,reverse=zero),pool)
    assert len(seen)==448 and sha((O/'lock.json').read_bytes())==digest
    final={p:stats(check,p) for p in proposals}
    save('report.json',dict(utc=utc(),unique=len(seen),lock=digest,check=final,choice=choice,
         actual=final[choice],bootstrap=bootstrap(check,choice),
         layout='u8 records of 6 unsigned bytes in stats.json policy, opponent, then index order: landlord win 1/0, bombs, steps, DMC landlord zero checks, DMC landlord multi, changes. Reverse uses unchanged DMC farmers. sha32 is SHA256 per ordered deal, canonical compact JSON sorted L/down/up/bottom arrays. Directions little endian float32, guide.columns order 256/128. L and F from DMC team view. equal pools roles 1:1, both pools opponents 1:1. Development only, no external exclusion or significance claim.'))
    print(utc(),'completed',choice,flush=True)

if __name__=='__main__': main()
