"""D04 frozen paired exploration with two nonzero observation noise levels."""
import csv
from pathlib import Path
import torch
import numpy as np
from .ablation import actor,save
from .mission import record
from .encoder import pack
from .job import finish
from .persistence import draw
from .public import PublicEnv

DOC=Path("experiments/V2.3/E29_noise_pair")


@torch.no_grad()
def run():
    model,dev=actor()
    with (DOC.parent/"E28_mission/pairs.csv").open() as f:
        base={(int(r["seed"]),r["mode"]):r for r in csv.DictReader(f)}
    rows=[]
    first=None
    for sigma in (2,5):
        for rho in (0.,.85):
            rng=torch.Generator(device="cuda").manual_seed(42)
            envs=[PublicEnv(split="dev",sigma=sigma) for _ in dev["rows"]]
            frames=[e.reset(seed=r["map_seed"]) for e,r in zip(envs,dev["rows"])]
            for e,r in zip(envs,dev["rows"]):
                if e._plant.registry.manifest[r["map_seed"]]._asdict()!=r["map_hashes"]:
                    raise ValueError("map hashes")
            prev=None
            paths=[[e._plant.pos.tolist()] for e in envs]
            total=np.zeros(len(envs))
            for j in range(600):
                u,prev=draw(model,pack(frames,"cuda"),rng,prev,rho)
                if first is None:
                    first=u.copy()
                if not j and not np.array_equal(first,u):
                    raise ValueError("first action")
                for i,e in enumerate(envs):
                    if e._plant.done:
                        continue
                    frames[i],r,_,_=e.step(u[i])
                    total[i]+=r
                    paths[i].append(e._plant.pos.tolist())
            if not np.isfinite(total).all() or not all(e._plant.done for e in envs):
                raise ValueError("incomplete")
            for i,e in enumerate(envs):
                r=record(dict(finish(e._plant,total[i]),path_m=paths[i]),str(rho))
                b=base[(r["seed"],r["mode"])]
                rows.append(dict(r,sigma=sigma,delta=r["collected"]-int(b["collected"]),
                                 delta_cov=r["coverage"]-float(b["coverage"])))
            a=rows[-50:]
            print(sigma,rho,{k:round(float(np.mean([r[k] for r in a])),6) for k in
                              ("win","full","collected","coverage","edge","energy")},
                  "changed",sum(r["delta"]!=0 for r in a),flush=True)
        d=np.array([b["collected"]-a["collected"] for a,b in zip(rows[-100:-50],rows[-50:])])
        print("pair",int((d>0).sum()),int((d<0).sum()),int(d.min()),np.flatnonzero(d==d.min())+23000)
    save(DOC,rows)


if __name__=="__main__":
    run()
