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
arms=('iso','guided')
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
zero=t.zeros(386)
seen=set()
def deals(block,n):
    batch=[]
    hashes=[]
    for i in range(n):
        d=deck.copy()
        random.Random(int(sha(f'dmc-es-02b.v1/{block}/{i}'.encode()),16)).shuffle(d)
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

diff=[[],[]]
gaps=[]
scales=[]
features=[]
def adjusted(q,h,s,d):
    near=min(s.num_cards_left_dict[p] for p in P[1:])<=2
    b=t.tensor([x in bombs for x in s.legal_actions])
    v=t.tensor([near and not x for x in s.legal_actions])
    return q+h@d[:384]+d[384]*b+d[385]*v
def select(s,a,d,guide):
    q=score(s,a)
    j=int(q.argmax())
    if a!='DMC' or s.player_position!=L: return j
    assert len(hook)==1
    h=hook.pop()
    assert h.shape==(len(q),384) and t.isfinite(h).all()
    test=adjusted(q,h,s,zero)
    assert t.equal(test,q) and int(test.argmax())==j
    if guide and len(q)>1:
        r=int(q.argsort(descending=True,stable=True)[1])
        gaps.append(float(q[j]-q[r]))
        features.append(h[j]-h[r])
        scales.extend(q.tolist())
        for i,b in enumerate(opp):
            k=int(score(s,b).argmax())
            if k!=j: diff[i].append(unit(h[k]-h[j]))
    y=adjusted(q,h,s,d)
    assert t.isfinite(y).all()
    return int(y.argmax())

class Dummy:
    def act(self,_): return self.action

@t.inference_mode()
def play(arg):
    deal,a,d,reverse,guide=arg
    d=t.from_numpy(d)
    players={p:Dummy() for p in P}
    g=GameEnv(players)
    g.card_play_init(deepcopy(deal))
    checks=0
    while not g.game_over:
        assert g.step_count<162
        s=visible(g.game_infoset)
        p=s.player_position
        who='DMC' if (p==L)!=reverse else a
        checks+=int(who=='DMC' and p==L)
        j=select(s,who,d,guide)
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
    return [u,b,g.step_count,checks]

def stage(name,n,policies,pool=None):
    batch=deals(name,n)
    rows={p:{a:[] for a in opp} for p in policies}
    keys=[(p,a,i) for p in policies for a in opp for i in range(n)]
    jobs=[(batch[i],a,policies[p].numpy(),p=='reverse',name=='guide') for p,a,i in keys]
    results=pool.imap(play,jobs,chunksize=1) if pool else map(play,jobs)
    with (O/(name+'.jsonl')).open('xb') as f:
        for count,((p,a,i),row) in enumerate(zip(keys,results,strict=True),1):
            if count%128==0: print(utc(),name,count,'of',len(keys),flush=True)
            f.write(dump([p,a,i,*row])+b'\n')
            f.flush()
            rows[p][a].append(row)
    print(utc(),name,len(keys),flush=True)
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

def main():
    base={'base':zero}
    guide=stage('guide',8,base)
    m=float(np.median([x for x in gaps if x>0]))
    assert np.isfinite(m) and m>0
    G=t.stack([unit(t.stack(v).mean(0)) if v else t.zeros(384) for v in diff])
    X=t.stack(features)
    cap=0.1*float(head.weight.norm())
    rng=t.Generator(device='cpu').manual_seed(240213)
    noise=t.randn(4,384,generator=rng)
    coef=t.randn(4,4,generator=rng)
    info=dict(**meta,m=m,cap=cap,multi=len(gaps),positive=sum(x>0 for x in gaps),
        q_min_mean_max_std=[float(fn(scales)) for fn in (np.min,np.mean,np.max,np.std)],
        disagreement=[len(v)/len(gaps) for v in diff],zero_guide=[bool(x.norm()==0) for x in G],
        seed=240213,coefficients=coef.tolist(),noise_hash=sha(raw(noise)),directions={})
    (O/'guidance.f32').write_bytes(raw(G))
    candidates={}
    for arm in arms:
        for i,r in enumerate(noise):
            w=unit(r)
            uv=t.zeros(2)
            if arm=='guided':
                w=unit(w+coef[i,0]*G[0]+coef[i,1]*G[1])
                uv=coef[i,2:]*(0.5*m)
            proj=float(np.median((X@w).abs().numpy()))
            mult=min(cap,0.5*m/proj) if proj else cap
            d=t.cat((w*mult,uv))
            assert t.isfinite(d).all() and d[:384].norm()<=cap+1e-6
            k=arm+str(i)
            info['directions'][k]=dict(projection=proj,scale=mult,capped=mult==cap,zero=bool(w.norm()==0))
            candidates[k+'+']=d
            candidates[k+'-']=-d
            (O/(k+'.f32')).write_bytes(raw(d))
    binding=sha(dump(files)).encode()
    def policy(d): return sha(binding+raw(d))
    info['policy_sha']={k:policy(d) for k,d in {**base,**candidates}.items()}
    save('guide.json',info)
    with mp.get_context('fork').Pool(3) as pool:
        search=stage('search',24,candidates,pool)
        proposals=base.copy()
        fit={}
        for arm in arms:
            ids=[k for k in candidates if k.startswith(arm)]
            f=np.array([fitness(search[k]) for k in ids])
            z=(f-f.mean())/f.std() if f.std()>0 else np.zeros(8)
            fit[arm]=dict(ids=ids,fitness=f.tolist(),z=z.tolist())
            update=(t.stack([candidates[k] for k in ids]).double()*t.from_numpy(z)[:,None]).mean(0).float()
            assert t.isfinite(update).all()
            proposals[arm]=update
            (O/(arm+'.f32')).write_bytes(raw(update))
        fit['by_opponent']={k:{a:pair(v,v) for a in opp for v in [[(r[0],adp(r)) for r in s[a]]]} for k,s in search.items()}
        save('search.json',fit)
        gate=stage('gate',24,proposals,pool)
        gs={k:stats(gate,k) for k in proposals}
        locked={}
        for arm in arms:
            v=gs[arm]
            both=v['both']['L']
            accept=both['net']>0 and both['sumDelta']>=0 and all(v[a]['L']['net']>=0 for a in opp)
            locked[arm]=arm if accept else 'base'
        lock=dict(utc=utc(),choices=locked,gate=gs,hashes={k:policy(d) for k,d in proposals.items()})
        save('lock.json',lock)
        digest=sha((O/'lock.json').read_bytes())
        save('lock_hash.json',dict(sha256=digest,utc=utc()))
        print(utc(),'locked',locked,digest,flush=True)
        check=stage('check',64,dict(**proposals,reverse=zero),pool)
    assert len(seen)==120 and sha((O/'lock.json').read_bytes())==digest
    final={k:stats(check,k) for k in proposals}
    counts={}
    for name,n in zip(('guide','search','gate','check'),(16,768,144,512)):
        data=[json.loads(l) for l in (O/(name+'.jsonl')).read_bytes().splitlines()]
        assert len(data)==n==len({tuple(r[:3]) for r in data})
        counts[name]=dict(games=n,steps=sum(r[-2] for r in data),zero_checks=sum(r[-1] for r in data))
    save('report.json',dict(utc=utc(),counts=counts,unique=120,lock=digest,check=final,
         actual={a:final[k] for a,k in locked.items()},guide=stats(guide,'base'),
         layout='jsonl: policy,opponent,index,landlord +/-1,bombs,steps,zero checks. sha.json ordered by index. f32 little-endian: guidance WP/ADP 2x384, arm+i positive 386 (minus implicit), arm proposal 386. L/F DMC side, equal pooled 1:1, both opponents pooled. Paired repeated deals; internal uniqueness only. Development diagnostics only.'))
    print(utc(),'complete',counts)
if __name__=='__main__': main()
