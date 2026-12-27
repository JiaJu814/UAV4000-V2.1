"""Same-frame comparison of two frozen D04 action heads."""
import json
from pathlib import Path
import numpy as np
import torch
from v22_fog.networks import weight_hash
from .ablation import actor,save
from .encoder import pack,Batch
from .live import JOB
from .public import PublicEnv

DOC=Path("experiments/V2.3/E19_heading")


@torch.no_grad()
def run():
    model,dev=actor()
    _,l=JOB.components()
    initial=l.actor.eval()
    metrics=json.loads((DOC.parent/"E16_bias/metrics.json").read_bytes())
    if weight_hash(initial)!=metrics["initial"]["actor"]:
        raise ValueError("initial weights")
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=r["map_seed"]) for e,r in zip(envs,dev["rows"])]
    ref=np.array([r["path_m"] for r in dev["rows"]])
    hits=(ref>=4000).any(axis=2)
    if not hits.any(1).all():
        raise ValueError("missing edge")
    ids=np.arange(50)
    axes=(ref[ids,hits.argmax(1),1]>=4000).astype(int)
    models=(initial,model)
    zero=Batch(*(torch.zeros_like(x) for x in pack(frames,"cuda")))
    samples=[]
    for step in range(600):
        x=pack(frames,"cuda")
        values=[]
        for m in models:
            h=m.trunk(x)
            mu=m.mean(h)
            proj=h@m.mean.weight.T
            if not torch.allclose(mu,proj+m.mean.bias,atol=1e-6,rtol=0):
                raise ValueError("projection")
            values.extend([mu,proj])
        samples.append(torch.stack(values).cpu().numpy()[:,ids,axes])
        frames=[]
        for i,(e,a) in enumerate(zip(envs,mu.tanh().cpu().numpy())):
            f,_,_,_=e.step(a)
            if not np.array_equal(e._plant.pos,ref[i,step+1]):
                raise ValueError((i,step))
            frames.append(f)
    data=np.stack(samples).astype(float)
    rows=[]
    for k,m in enumerate(models):
        b=m.mean.bias.cpu().numpy()
        z=m(zero)[0][0].cpu().numpy()
        for i,ax in enumerate(axes):
            raw=data[:,2*k,i]
            hidden=data[:,2*k+1,i]
            rows.append(dict(seed=23000+i,axis="xy"[ax],stage=("initial","final")[k],
                             bias=float(b[ax]),zero=float(z[ax]),mu=raw.mean(),proj=hidden.mean(),
                             positive=(raw>0).mean(),without=(hidden>0).mean(),
                             flip=((raw>0)!=(hidden>0)).mean(),late=raw[-120:].mean(),
                             early=raw[:120].mean()))
        print(k,b,z,{j:float(np.mean([r[j] for r in rows[-50:]]))
                      for j in ("mu","proj","positive","without","flip","early","late")})
    save(DOC,rows)


if __name__=="__main__":
    run()
