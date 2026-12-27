"""D04: action change over the last PPO rollout, paired on final frames."""
from pathlib import Path
import numpy as np
import torch
from .ablation import actor,save
from .live import JOB,ROOT,KEY,cp
from .encoder import pack
from .public import PublicEnv

DOC=Path("experiments/V2.3/E22_shift")


@torch.no_grad()
def run():
    final,dev=actor()
    s=cp.read_file(ROOT/"checkpoints"/KEY/"previous.pt",JOB.identity())
    if s["steps"]!=10000:
        raise ValueError("unexpected update")
    _,l=JOB.components()
    l.restore(s["learner"],10000)
    old=l.actor.eval()
    envs=[PublicEnv(split="dev") for _ in dev["rows"]]
    frames=[e.reset(seed=r["map_seed"]) for e,r in zip(envs,dev["rows"])]
    ref=np.array([r["path_m"] for r in dev["rows"]])
    hits=(ref>=4000).any(axis=2)
    cuts=hits.argmax(axis=1)
    if not hits.any(axis=1).all() or min(cuts)<=150 or max(cuts)>=600:
        raise ValueError("window mismatch")
    ids=np.arange(len(envs))
    axes=(ref[ids,cuts,1]>=4000).astype(int)
    data=[]
    for j in range(600):
        x=pack(frames,"cuda")
        u,_,_,v=old.act(x)
        a,_,_,b=final.act(x)
        a=a.cpu().numpy()
        data.append(np.stack([u.cpu().numpy()[ids,axes],a[ids,axes],v.cpu().numpy(),b.cpu().numpy()]))
        frames=[]
        for i,e in enumerate(envs):
            f,_,t,h=e.step(a[i])
            if (t or h)!=(j==599) or not np.array_equal(e._plant.pos,ref[i,j+1]):
                raise ValueError("path mismatch")
            frames.append(f)
    data=np.stack(data).astype(float)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite output")
    rows=[]
    for i,cut in enumerate(cuts):
        for phase,sl in (("early",slice(25,150)),("late",slice(cut,None))):
            u,a,v,b=data[sl,:,i].T
            rows.append(dict(seed=23000+i,phase=phase,steps=len(u),axis="xy"[axes[i]],
                             old=u.mean(),final=a.mean(),delta=(a-u).mean(),
                             old_pos=(u>0).mean(),final_pos=(a>0).mean(),
                             v_old=v.mean(),v_final=b.mean()))
    save(DOC,rows)
    for phase in ("early","late"):
        part=[r for r in rows if r["phase"]==phase]
        print(phase,{k:float(np.mean([r[k] for r in part])) for k in list(part[0])[4:]},
              sum(r["delta"]>0 for r in part),min(r["delta"] for r in part),max(r["delta"] for r in part))


if __name__=="__main__":
    run()
