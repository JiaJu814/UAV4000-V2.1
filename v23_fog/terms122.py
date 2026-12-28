"""Exact additive decomposition with the observed normalization scale."""
from .signal85 import (BASE,CACHE,ARMS,make_job,cp,ARLearner,weight_hash,read,DOC,
                       torch,queue,pack,PublicEnv,np)
from .retire120 import Pending,read as table
from .repeat115 import OUT as PREV,trajectory
from .bearing113 import save

OUT=PREV.parent/"E122_terms"


@torch.no_grad()
def evaluate(arm,own=None):
    root=BASE/arm
    key=f"D04-{arm}-42"
    job=make_job(arm)
    state,source=cp.restore(root/"checkpoints"/key,job.identity())
    assert state["steps"]==12000 and state["status"]=="finished" and source=="resume.pt"
    learner=ARLearner(job)
    learner.restore(state["learner"],12000)
    model=learner.actor.eval()
    digest=weight_hash(model)
    ref=read(CACHE/arm/"sigma0.json")
    assert digest==ref["digest"]==read(DOC/"evidence.json")[arm]["actor"]
    with np.load(CACHE/arm/"sigma0.npz") as f:
        pos,a,end=f["pos"],f["actions"],f["end"]
    assert np.all(end==600)
    envs=[PublicEnv(split="dev") for i in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    groups=dict(own=slice(0,11),node=slice(11,75),grid=slice(75,139))
    if own is not None:
        groups={**own,"node":groups["node"],"grid":groups["grid"]}
    keys=[*groups,"bias","last","total"]
    rows=[dict(seed=23000+i,axis=axis,n=0,err=0.,**{k:0. for k in keys},
               **{k+"_pos":0 for k in keys}) for i in range(50) for axis in range(2)]
    enc,layer,norm,_=model.trunk
    assert not norm.elementwise_affine
    counts=np.zeros(50,int)
    for t in range(600):
        x=pack(frames,"cuda")
        u,mu,_,_=model.act(x)
        actual=u.cpu().numpy()
        assert np.array_equal(actual,a[:,t])
        if (pos[:,t]==4000).any():
            h=enc(x)
            scale=(layer(h).var(dim=1,unbiased=False,keepdim=True)+norm.eps).sqrt()
            w=model.far.weight
            z=norm(layer(h))
            gain=torch.where(z==0,torch.ones_like(z),z.tanh()/z)
            def part(b):
                return (((b-b.mean(dim=1,keepdim=True))/scale)*gain)@w.T
            parts=[part(h[:,s]@layer.weight[:,s].T) for s in groups.values()]
            parts.extend([part(layer.bias[None,:]),model.far.bias.expand_as(mu),mu])
            values=torch.stack(parts,dim=2).cpu().numpy().astype(float)
        for i,e in enumerate(envs):
            p=e._plant
            _,path,_,hit=trajectory(p.pos,p.vel,actual[i])
            assert np.array_equal(path[-1],pos[i,t+1])
            if hit:
                counts[i]+=1
                for axis in np.flatnonzero(p.pos==4000):
                    v=values[i,axis]
                    err=abs(v[:-1].sum()-v[-1])
                    assert err<1e-5
                    r=rows[2*i+axis]
                    r["n"]+=1
                    r["err"]=max(r["err"],err)
                    for k,value in zip(keys,v,strict=True):
                        r[k]+=value
                        r[k+"_pos"]+=int(value>0)
            frames[i],_,_,_=e.step(actual[i])
    assert weight_hash(model)==digest
    assert counts.tolist()==[int(r["wall"]) for r in table(PREV.parent/"E121_outward")]
    for axis in range(2):
        g=rows[axis::2]
        n=sum(r["n"] for r in g)
        print(axis,n,max(r["err"] for r in g))
        print([(k,round(float(sum(r[k] for r in g)/n),6),sum(r[k+"_pos"] for r in g)) for k in keys])
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        save(evaluate("persistent"),OUT)
