"""Whole-flight D04 comparison; no wall events used by the sampler."""
from pathlib import Path
import numpy as np
import torch
from .ablation import actor,save
from .encoder import pack
from .job import finish
from .persistence import draw
from .public import PublicEnv

DOC=Path("experiments/V2.3/E28_mission")


def record(r,mode):
    p=np.asarray(r["path_m"])[1:]
    if len(p)!=r["steps"] or not np.isfinite(p).all():
        raise ValueError("invalid trajectory")
    row=dict(seed=r["map_seed"],mode=mode,steps=len(p),win=int(r["success"]),
             full=int(r["full"]),collected=r["collected_nodes"],found=r["found_nodes"],
             coverage=r["coverage"],service=r["rx_s"],energy=r["total_energy_j"],
             edge=(np.minimum(p,4000-p).min(axis=1)<=5).mean(),
             end_min=np.minimum(p[-1],4000-p[-1]).min(),reason=r["reason"])
    if not all(np.isfinite(v) for v in row.values() if not isinstance(v,str)):
        raise ValueError("nonfinite score")
    return row


@torch.no_grad()
def run():
    model,dev=actor()
    rows=[record(r,"mean") for r in dev["rows"]]
    for rho in (0.,.85):
        rng=torch.Generator(device="cuda").manual_seed(42)
        group=[PublicEnv(split="dev") for _ in dev["rows"]]
        frames=[e.reset(seed=r["map_seed"]) for e,r in zip(group,dev["rows"])]
        for e,r in zip(group,dev["rows"]):
            if e._plant.registry.manifest[r["map_seed"]]._asdict()!=r["map_hashes"]:
                raise ValueError("wrong map")
        paths=[[e._plant.pos.tolist()] for e in group]
        totals=np.zeros(len(group))
        prev=None
        for j in range(600):
            u,prev=draw(model,pack(frames,"cuda"),rng,prev,rho)
            if not j and not rho:
                first=u.copy()
            if not j and not np.array_equal(u,first):
                raise ValueError("first actions")
            for i,e in enumerate(group):
                if not e._plant.done:
                    frames[i],reward,_,_=e.step(u[i])
                    totals[i]+=reward
                    paths[i].append(e._plant.pos.tolist())
            if all(e._plant.done for e in group):
                break
        if not np.isfinite(totals).all() or not all(e._plant.done for e in group):
            raise ValueError("incomplete mission")
        for e,r,p in zip(group,totals,paths):
            rows.append(record(dict(finish(e._plant,r),path_m=p),str(rho)))
    save(DOC,rows)
    for i in (0,50,100):
        a=rows[i:i+50]
        print(a[0]["mode"],{k:round(float(np.mean([r[k] for r in a])),6) for k in list(a[0])[2:-1]})
    for k in ("collected","edge","coverage","energy"):
        diff=np.array([y[k]-x[k] for x,y in zip(rows[50:100],rows[100:])])
        print(k,(diff>0).sum(),(diff<0).sum(),23000+diff.argmin(),diff.min(),23000+diff.argmax(),diff.max())


if __name__=="__main__":
    run()
