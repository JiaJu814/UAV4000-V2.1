"""Closed-loop D04 measurement noise, frozen public policy only."""
from pathlib import Path
import numpy as np
import torch
from .ablation import actor,save
from .encoder import pack
from .public import PublicEnv
from .job import finish

DOC=Path("experiments/V2.3/E18_noise_flight")


def summarize(r,sigma,dist):
    x,y=r["path_m"][-1]
    return dict(seed=r["map_seed"],sigma=sigma,steps=r["steps"],collected=r["collected_nodes"],
                found=r["found_nodes"],coverage=r["coverage"],full=int(r["full"]),
                success=int(r["success"]),x=x,y=y,top=int(y==4000),reason=r["reason"],
                max_distance=dist)


@torch.no_grad()
def run():
    model,ref=actor()
    rows=[summarize(r,0,0.) for r in ref["rows"]]
    for sigma in (2,5):
        envs=[PublicEnv(split="dev",sigma=sigma) for _ in ref["rows"]]
        frames=[]
        paths=[]
        for e,r in zip(envs,ref["rows"]):
            frames.append(e.reset(seed=r["map_seed"]))
            p=e._plant
            if p.registry.manifest[p.map_seed]._asdict()!=r["map_hashes"]:
                raise ValueError("map mismatch")
            paths.append([p.pos.tolist()])
        total=[0.]*len(envs)
        for j in range(600):
            ids=[i for i,e in enumerate(envs) if not e._plant.done]
            if not ids:
                break
            u=model.act(pack([frames[i] for i in ids],"cuda"))[0].cpu().numpy()
            if not np.isfinite(u).all():
                raise ValueError("invalid policy output")
            for i,a in zip(ids,u):
                frames[i],reward,_,_=envs[i].step(a)
                total[i]+=reward
                paths[i].append(envs[i]._plant.pos.tolist())
        for i,(e,r,path) in enumerate(zip(envs,ref["rows"],paths)):
            if not e._plant.done or not np.isfinite(total[i]):
                raise ValueError("invalid episode")
            d=np.array(path)-np.array(r["path_m"][:len(path)])
            row=dict(finish(e._plant,total[i]),path_m=path)
            rows.append(summarize(row,sigma,float(np.linalg.norm(d,axis=1).max())))
    for sigma in (0,2,5):
        a=[r for r in rows if r["sigma"]==sigma]
        print(sigma,{k:np.mean([r[k] for r in a]) for k in
              ("collected","coverage","found","full","success","top","max_distance")})
        print("changed",sum(r["collected"]!=s["collected"] for r,s in zip(rows,a)),
              "peak",max(r["max_distance"] for r in a))
    save(DOC,rows)


if __name__=="__main__":
    run()
