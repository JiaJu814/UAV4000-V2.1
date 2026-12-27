"""D04 same-frame interventions, never fed back to the simulator."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .live import JOB,KEY,ROOT,cp
from .encoder import pack
from .public import PublicEnv
from v22_fog.networks import weight_hash

DOC=Path("experiments/V2.3/E17_ablation")


def actor():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _,learner=JOB.components()
    model=learner.actor.eval()
    packet=cp.read_file(ROOT/"checkpoints"/KEY/"final.pt",JOB.identity(),"actor")
    model.load_state_dict(packet["actor"])
    dev=json.loads((ROOT/"logs"/KEY/"dev.json").read_bytes())[0]
    if weight_hash(model)!=dev["actor_sha256"] or [r["map_seed"] for r in dev["rows"]]!=list(range(23000,23050)):
        raise ValueError("mismatched reference")
    return model,dev


def interventions(x):
    nodes=x.nodes.clone()
    nodes[...,2::5]=0
    return x._replace(nodes=nodes),x._replace(coverage=torch.zeros_like(x.coverage))


def save(doc,rows):
    with (doc/"pairs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def run():
    model,dev=actor()
    envs=[PublicEnv(split="dev") for _ in dev["rows"]]
    frames=[e.reset(seed=r["map_seed"]) for e,r in zip(envs,dev["rows"])]
    ref=np.array([r["path_m"] for r in dev["rows"]])
    actions=[]
    for j in range(600):
        x=pack(frames,"cuda")
        u=torch.stack([model.act(z)[0] for z in (x,*interventions(x))]).cpu().numpy()
        if not np.isfinite(u).all():
            raise ValueError("nonfinite action")
        actions.append(u)
        frames=[]
        for i,e in enumerate(envs):
            frame,_,t,h=e.step(u[0,i])
            if bool(t or h)!=(j==599) or not np.array_equal(e._plant.pos,ref[i,j+1]):
                raise ValueError((i,j,"trajectory mismatch"))
            frames.append(frame)
    actions=np.stack(actions)
    rows=[]
    for i,p in enumerate(ref):
        hits=np.flatnonzero((p>=4000).any(axis=1))
        if not len(hits):
            raise ValueError("expected all recorded flights to hit edge")
        cut=int(hits[0])
        axis=int(p[cut,1]>=4000)
        for phase,sl in (("before",slice(None,cut)),("after",slice(cut,None))):
            v=actions[sl,:,i,axis].astype(float)
            if not len(v):
                raise ValueError("empty phase")
            r=dict(seed=23000+i,phase=phase,axis="xy"[axis],frames=len(v))
            for k,name in enumerate(("base","radio","coverage")):
                r[name]=v[:,k].mean()
                r[name+"_positive"]=(v[:,k]>0).mean()
                if k:
                    r[name+"_abs"]=abs(v[:,k]-v[:,0]).mean()
            rows.append(r)
    save(DOC,rows)
    for phase in ("before","after"):
        a=[r for r in rows if r["phase"]==phase]
        print(phase,sum(r["axis"]=="y" for r in a),{k:np.mean([r[k] for r in a]) for k in list(a[0])[3:]})


if __name__=="__main__":
    run()
