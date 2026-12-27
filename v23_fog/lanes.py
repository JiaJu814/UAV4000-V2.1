"""Per-lane additive credit and restandardized delete-one diagnostics."""
from pathlib import Path
import torch
from v22_fog.networks import weight_hash
from .ablation import actor,save
from .credit import components,split
from .encoder import Batch
from .gradient import contact,grad,losses
from .live import JOB,KEY,ROOT,cp

DOC=Path("experiments/V2.3/E25_lanes")


def run():
    model,dev=actor()
    l,parts,last,raw=components()
    old=l.actor
    h=weight_hash(old)
    pieces=split(l,parts,last,raw)
    x,axes=contact(model,dev)
    q=grad(old(x)[0].tanh().gather(1,axes[:,None]).mean(),old)
    a,b,c,z,lp,adv,_=l.u.data
    ratio=(old.evaluate(Batch(a,b,c),z)[0]-lp).exp()
    if (ratio-1).abs().max()>.0001 or raw.shape!=(125,16):
        raise ValueError("unexpected PPO batch")
    ids=torch.arange(2000,device="cuda")%16
    service=pieces["service"]+pieces["collect"]
    lanes=cp.read_file(ROOT/"checkpoints"/KEY/"previous.pt",JOB.identity())["flights"]["lanes"]
    base=-float(q@grad(losses(l,slice(None))["policy"],old))
    expected=float(q@grad((ratio*service).mean(),old))
    rows=[]
    for i,(job,_) in enumerate(lanes):
        mask=ids==i
        rest=raw.flatten()[~mask]
        scaled=(rest-rest.mean())/(rest.std(unbiased=False)+1e-8)
        omit=float(q@grad((ratio[~mask]*scaled).mean(),old))
        def contribution(v):
            return float(q@grad((ratio[mask]*v[mask]).sum()/2000,old))
        rows.append(dict(seed=job["seed"],lane=i,credit=contribution(adv),
                         service=contribution(service),omit=omit,change=omit-base))
    for k,v in (("credit",base),("service",expected)):
        if not abs(sum(r[k] for r in rows)-v)<=1e-4:
            raise ValueError("inconsistent contributions")
    if not weight_hash(old)==h:
        raise ValueError("weight change")
    for k in ("credit","service","omit"):
        ranked=sorted(rows,key=lambda r:r[k])
        print(k,sum(r[k]>0 for r in rows),[(r["seed"],r[k]) for r in (ranked[0],ranked[-1])])
    save(DOC,rows)


if __name__=="__main__":
    run()
