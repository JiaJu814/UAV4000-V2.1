"""CPU differential replay. Child never reads the reference trajectory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from . import checkpoint
from .check_signal import write_table
from .encoder import pack
from .policy import Policy
from .public import PublicEnv
from .signal import SIGMAS

CASES=[(i,s) for i in (21000,21003) for s in SIGMAS]
DOC=Path("experiments/V2.3/E11_replay")


@torch.no_grad()
def segment(env,frame,model,rng):
    hashes=[]
    for _ in range(60):
        x=pack([frame])
        u,z,lp,v=model.act(x,generator=rng)
        lp2,v2,_=model.evaluate(x,z)
        if not torch.equal(lp,lp2) or not torch.equal(v,v2) or u.abs().max()>1:
            raise ValueError("action or likelihood mismatch")
        nxt,r,t,h=env.step(u[0].numpy())
        if t or h:
            raise ValueError("early end")
        digest=hashlib.sha256()
        for item in (*frame,u,z,lp,v,*nxt,r,t,h):
            a=np.asarray(item)
            if not np.isfinite(a).all():
                raise ValueError("nonfinite trace")
            digest.update(a.tobytes())
        hashes.append(digest.hexdigest())
        frame=nxt
    return frame,hashes


def case(root,seed,sigma,child):
    folder=root/f"{seed}-{sigma}"
    torch.manual_seed(999 if child else 42)
    model=Policy().eval()
    rng=torch.Generator().manual_seed(999 if child else 42)
    job=dict(schema="D04/policy/1",seed=seed,sigma=sigma,tick=60)
    if child:
        env,f,src=checkpoint.restore(folder,seed=seed,sigma=sigma)
        s,role=checkpoint.cp.restore(folder/"policy",job)
        if src!=role or src!="resume.pt" or env._plant.steps!=60:
            raise ValueError("invalid replay pair")
        model.load_state_dict(s["weights"])
        rng.set_state(s["rng"])
    else:
        env=PublicEnv(sigma=sigma)
        f=env.reset(seed=seed)
        f,_=segment(env,f,model,rng)
        checkpoint.save(folder,env)
        checkpoint.cp.save(folder/"policy",job,dict(weights=model.state_dict(),rng=rng.get_state()))
    return segment(env,f,model,rng)[1]


def audit():
    rows=[]
    with TemporaryDirectory() as tmp:
        refs=[case(Path(tmp),i,s,False) for i,s in CASES]
        run=subprocess.run([sys.executable,"-B","-m","v23_fog.replay_policy","--child",tmp],
                           capture_output=True,text=True,timeout=120)
        if run.returncode:
            raise RuntimeError(run.stderr)
        trials=json.loads(run.stdout)
        if len(trials)!=len(refs):
            raise ValueError("missing case")
        for (i,s),a,b in zip(CASES,refs,trials):
            same=sum(x==y for x,y in zip(a,b))
            rows.append(dict(seed=i,sigma=s,cut=60,matched=same,
                             reference=hashlib.sha256("".join(a).encode()).hexdigest(),
                             resumed=hashlib.sha256("".join(b).encode()).hexdigest()))
            write_table(DOC/"maps.csv",rows)
            if a!=b or same!=60:
                raise ValueError((i,s,same))
    print(len(rows),sum(r["matched"] for r in rows))


if __name__=="__main__":
    torch.set_num_threads(1)
    if len(sys.argv)==3 and sys.argv[1]=="--child":
        print(json.dumps([case(Path(sys.argv[2]),i,s,True) for i,s in CASES]))
    else:
        audit()
