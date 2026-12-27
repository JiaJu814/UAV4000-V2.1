"""Matched deterministic and stochastic continuations at the first far wall."""
from itertools import groupby
from pathlib import Path
import numpy as np
import torch
from .ablation import actor,save
from .bundle import digest
from .checkpoint import snapshot,_hydrate,identity
from .public import PublicEnv,observe
from .encoder import pack

DOC=Path("experiments/V2.3/E26_escape")


def advance(e,u,ref=None):
    _,r,t,h=e.step(u)
    p=e._plant.pos.copy()
    if t or h or not np.isfinite(r) or not np.isfinite(p).all():
        raise ValueError("invalid step")
    if ref is not None and not np.array_equal(p,ref):
        raise ValueError((e._plant.map_seed,e._plant.steps,"path mismatch"))
    return p


def starts(model,dev):
    paths=np.array([r["path_m"] for r in dev["rows"]])
    hit=(paths>=4000).any(axis=2)
    cuts=hit.argmax(axis=1)
    if not hit.any(axis=1).all() or max(cuts)+120>=600:
        raise ValueError("invalid reference window")
    envs=[PublicEnv(split="dev") for _ in cuts]
    for e,r in zip(envs,dev["rows"]):
        e.reset(seed=r["map_seed"])
    for j in range(max(cuts)):
        u=model.act(pack([observe(e._plant) for e in envs],"cuda"))[0].cpu().numpy()
        for i,e in enumerate(envs):
            if j<cuts[i]:
                advance(e,u[i],paths[i,j+1])
    return envs,paths,cuts


def clone(e):
    other=PublicEnv(split="dev")
    other.reset(seed=e._plant.map_seed)
    _hydrate(other,snapshot(e),"memory")
    if identity(other._plant)!=identity(e._plant) or digest(snapshot(other))!=digest(snapshot(e)):
        raise ValueError("state mismatch")
    return other


def summary(seed,axis,cut,mode,u,p,rx):
    inward=u[:,axis]<0
    d=4000-p[:,axis]
    near=np.minimum(p,4000-p).min(axis=1)
    return dict(seed=seed,mode=mode,axis="xy"[axis],cut=cut,inward=inward.mean(),
                streak=max((len(list(g)) for k,g in groupby(inward) if k),default=0),
                peak=d.max(),end=d[-1],escape=int(d.max()>=100),
                interior=near.max(),inside=int(near.max()>=100),last_min=near[-1],
                returns=int(((d[:-1]>0)&(d[1:]==0)).sum()),rx=rx)


@torch.no_grad()
def run():
    model,dev=actor()
    envs,ref,cuts=starts(model,dev)
    branches=[clone(e) for e in envs]
    rng=torch.Generator(device="cuda").manual_seed(42)
    rows=[]
    for name,group,g in (("mean",envs,None),("sample",branches,rng)):
        rx=[e._plant.rx_s for e in group]
        actions,paths=[],[]
        for j in range(120):
            x=pack([observe(e._plant) for e in group],"cuda")
            u=model.act(x,generator=g)[0].cpu().numpy()
            actions.append(u)
            paths.append([advance(e,u[i],ref[i,cuts[i]+j+1] if g is None else None)
                          for i,e in enumerate(group)])
        for i,e in enumerate(group):
            axis=int(ref[i,cuts[i],1]>=4000)
            rows.append(summary(e._plant.map_seed,axis,cuts[i],name,np.array(actions)[:,i],
                                np.array(paths)[:,i],e._plant.rx_s-rx[i]))
        a=rows[-len(group):]
        for k in list(a[0])[4:]:
            print(name,k,float(np.mean([r[k] for r in a])),max(r[k] for r in a),sum(r[k]>0 for r in a))
    save(DOC,rows)


if __name__=="__main__":
    run()
