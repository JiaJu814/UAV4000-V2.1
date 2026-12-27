"""Recover the last sampling window, without calling the PPO optimizer."""
from pathlib import Path
import numpy as np
import torch
from .ablation import save
from .bundle import digest
from .encoder import pack
from .public import observe
from .live import JOB,ROOT,KEY,cp
from .reward_audit import score

DOC=Path("experiments/V2.3/E21_exposure")


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=ROOT/"checkpoints"/KEY
    before,after=[cp.read_file(folder/name,JOB.identity()) for name in ("previous.pt","resume.pt")]
    if (before["steps"],after["steps"])!=(10000,12000):
        raise ValueError("unexpected snapshots")
    f,l=JOB.components()
    f.restore(before["flights"])
    l.restore(before["learner"],before["steps"])
    rows=[dict(seed=e.map_seed,lane=i,start=e.steps,start_x=e.pos[0],start_y=e.pos[1],
               home=0,far=0,near_far=0,wall=0,rx=0.,reward=0.,end=0,peak=0.)
          for i,e in enumerate(f.envs)]
    for j in range(125):
        x=pack([observe(e) for e in f.envs],"cuda")
        actions=l.actor.act(x,generator=l.g)[0].cpu().numpy()
        for i,(e,u,r) in enumerate(zip(f.envs,actions,rows)):
            event,end=score(e,u)
            if end:
                raise ValueError("unexpected episode boundary")
            f.total[i]+=event["reward"]
            r["reward"]+=event["reward"]
            r["rx"]+=event["rx"]
            r["wall"]+=event["hits"]
            r["home"]+=int(e.pos.min()==0)
            r["far"]+=int(e.pos.max()==4000)
            r["near_far"]+=int(e.pos.max()>=3995)
            r["peak"]=max(r["peak"],float(e.pos.max()))
            r.update(end=e.steps,end_x=e.pos[0],end_y=e.pos[1])
    if digest(f.snapshot())!=digest(after["flights"]):
        raise ValueError("flight replay mismatch")
    if not torch.equal(l.g.get_state(),after["learner"]["action"]):
        raise ValueError("action stream mismatch")
    save(DOC,rows)
    print(rows[0])
    print({k:sum(r[k] for r in rows) for k in ("wall","home","far","near_far","rx","reward")})
    print(max(r["peak"] for r in rows),sum(r["rx"]==0 for r in rows))


if __name__=="__main__":
    run()
