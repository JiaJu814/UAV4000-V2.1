"""Inference-only temporal correlation. No wall information enters the sampler."""
import csv
from pathlib import Path
import numpy as np
import torch
from .ablation import actor,save
from .escape import starts,clone,advance,summary
from .public import observe
from .encoder import pack

DOC=Path("experiments/V2.3/E27_persistence")


def draw(model,x,rng,previous,rho):
    mu,ls,_=model(x)
    innovation=torch.randn(mu.shape,device=mu.device,dtype=mu.dtype,generator=rng)
    noise=innovation if previous is None or rho==0 else rho*previous+(1-rho*rho)**.5*innovation
    action=(mu+ls.exp()*noise).tanh()
    if not torch.isfinite(action).all():
        raise ValueError("nonfinite action")
    return action.cpu().numpy(),noise


def completed(e):
    return int((e._plant.discovered & (e._plant.left_s==0)).sum())


@torch.no_grad()
def run():
    model,dev=actor()
    envs,ref,cuts=starts(model,dev)
    with (DOC.parent/"E26_escape/pairs.csv").open() as f:
        baseline={int(r["seed"]):r for r in csv.DictReader(f) if r["mode"]=="sample"}
    rows=[]
    for rho in (0.,.85):
        group=[clone(e) for e in envs]
        rng=torch.Generator(device="cuda").manual_seed(42)
        previous=None
        actions,paths=[],[]
        for j in range(120):
            x=pack([observe(e._plant) for e in group],"cuda")
            u,previous=draw(model,x,rng,previous,rho)
            if not j and not rho:
                first=u.copy()
            if not j and not np.array_equal(first,u):
                raise ValueError("different first actions")
            actions.append(u)
            paths.append([advance(e,u[i]) for i,e in enumerate(group)])
        a,p=np.array(actions),np.array(paths)
        for i,e in enumerate(group):
            axis=int(ref[i,cuts[i],1]>=4000)
            r=summary(e._plant.map_seed,axis,cuts[i],"sample",a[:,i],p[:,i],
                      e._plant.rx_s-envs[i]._plant.rx_s)
            if not rho:
                base=baseline[r["seed"]]
                for k,v in r.items():
                    if isinstance(v,str):
                        if v!=base[k]:
                            raise ValueError(k)
                    elif not abs(float(v)-float(base[k]))<=1e-6:
                        raise ValueError(k)
            rows.append(dict(r,rho=rho,stay=int(r["last_min"]>=100),
                             collected=completed(e)-completed(envs[i]),
                             found=int(e._plant.discovered.sum()-envs[i]._plant.discovered.sum()),
                             cells=e._plant.covered_cells-envs[i]._plant.covered_cells))
        print(rho,{k:round(float(sum(r[k] for r in rows[-50:])),4) for k in
                   ("escape","inside","stay","rx","collected","found","cells","streak","interior","returns")})
    save(DOC,rows)


if __name__=="__main__":
    run()
