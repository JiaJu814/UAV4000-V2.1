"""Frozen local derivatives, no optimizer calls or checkpoint writes."""
from pathlib import Path
import numpy as np
import torch
from v22_fog.networks import weight_hash
from .ablation import actor,save
from .bundle import digest
from .encoder import Batch,pack
from .live import JOB,ROOT,KEY,cp
from .public import PublicEnv,observe
from .update import gae

DOC=Path("experiments/V2.3/E23_gradient")


@torch.no_grad()
def training():
    folder=ROOT/"checkpoints"/KEY
    a,b=[cp.read_file(folder/k,JOB.identity()) for k in ("previous.pt","resume.pt")]
    if (a["steps"],b["steps"])!=(10000,12000):
        raise ValueError("snapshot identity")
    f,l=JOB.components()
    f.restore(a["flights"])
    l.restore(a["learner"],10000)
    l.learn=lambda frames: None
    for j in range(125):
        _,episodes=f.tick(l,10000+16*j)
        if episodes:
            raise ValueError("unexpected reset")
    if (digest(f.snapshot())!=digest(b["flights"]) or
            not torch.equal(l.g.get_state(),b["learner"]["action"])):
        raise ValueError("rollout mismatch")
    own,nodes,cov,z,old,v,r,t,h=map(torch.stack,zip(*l.pending))
    last=l.actor(pack([observe(e) for e in f.envs],"cuda"))[2]
    adv,target=gae(r,torch.cat([v,last[None]]),t,h)
    x=Batch(*(a.flatten(0,1) for a in (own,nodes,cov)))
    l.u.begin(x,z.flatten(0,1),old.flatten(),adv.flatten(),target.flatten(),100,5)
    return l


@torch.no_grad()
def contact(final,dev):
    envs=[PublicEnv(split="dev") for _ in dev["rows"]]
    frames=[e.reset(seed=r["map_seed"]) for e,r in zip(envs,dev["rows"])]
    ref=np.array([r["path_m"] for r in dev["rows"]])
    hits=(ref>=4000).any(axis=2)
    cuts=hits.argmax(axis=1)
    if not hits.any(axis=1).all() or max(cuts)>=600:
        raise ValueError("no contact")
    axes=(ref[np.arange(len(cuts)),cuts,1]>=4000).astype(int)
    selected=[None]*len(envs)
    for j in range(600):
        u=final.act(pack(frames,"cuda"))[0].cpu().numpy()
        for i,e in enumerate(envs):
            if j==cuts[i]:
                selected[i]=frames[i]
            frames[i],_,_,_=e.step(u[i])
            if not np.array_equal(e._plant.pos,ref[i,j+1]):
                raise ValueError("path mismatch")
    return pack(selected,"cuda"),torch.tensor(axes,device="cuda")


def grad(loss,model):
    params=list(model.parameters())
    g=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
    result=torch.cat([(v if v is not None else torch.zeros_like(p)).flatten()
                      for p,v in zip(params,g)]).double()
    if not torch.isfinite(result).all():
        raise ValueError("gradient")
    return result


def losses(l,ids):
    a,b,c,z,old,adv,target=[v[ids] for v in l.u.data]
    lp,v,ent=l.actor.evaluate(Batch(a,b,c),z)
    ratio=(lp-old).exp()
    if not torch.isfinite(ratio).all() or (ratio-1).abs().max()>.0001:
        raise ValueError("old policy")
    return dict(policy=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean(),
                value=.5*(v-target).square().mean(),entropy=-.01*ent)


def probes(l,x,axes):
    result={}
    for name,batch in (("train",Batch(*l.u.data[:3])),("contact",x)):
        u=l.actor(batch)[0].tanh()
        for k,axis in enumerate("xy"):
            result[name+"_"+axis]=grad(u[:,k].mean(),l.actor)
        if name=="contact":
            result["normal"]=grad(u.gather(1,axes[:,None]).mean(),l.actor)
    return result


def run():
    final,dev=actor()
    l=training()
    model=l.actor
    h=weight_hash(model)
    x,axes=contact(final,dev)
    q=probes(l,x,axes)
    components=losses(l,slice(None))
    g={k:grad(v,model) for k,v in components.items()}
    total=grad(sum(components.values()),model)
    torch.testing.assert_close(sum(g.values()),total,atol=1e-5,rtol=1e-4)
    mask=torch.cat([torch.full((p.numel(),),name.startswith("trunk."),device="cuda")
                    for name,p in model.named_parameters()])
    cos=torch.nn.functional.cosine_similarity(g["policy"][mask],g["value"][mask],dim=0)
    rows=[]
    for k,v in dict(**g,total=total).items():
        row=dict(seed=42,component=k,norm=float(v.norm()),shared=float(v[mask].norm()),
                 cosine=float(cos),**{key:-float(a@v) for key,a in q.items()})
        rows.append(row)
        print(row)
    if weight_hash(model)!=h:
        raise ValueError("weights changed")
    save(DOC,rows)


if __name__=="__main__":
    run()
