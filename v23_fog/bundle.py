"""Independent diagnostic flight and synthetic PPO, committed together."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from . import checkpoint as ck
from .check_signal import write_table
from .public import PublicEnv
from .update import Update
from .test_update import start


def job(e):
    return dict(schema="D04/bundle/1",env=ck.identity(e._plant),seed=42,batch=4,epochs=2)


def save(root,e,u):
    return ck.cp.save(root,job(e),dict(env=ck.snapshot(e),update=u.snapshot(),
                                      progress=(e._plant.steps,u.cursor)))


def restore(root):
    e=PublicEnv(sigma=2)
    e.reset(seed=21000)
    state,source=ck.cp.restore(root,job(e))
    e,_,_=ck._hydrate(e,state["env"],source)
    u=Update.restore(state["update"])
    if state["progress"]!=(e._plant.steps,u.cursor):
        raise ValueError("inconsistent generation")
    return e,u,source


def digest(x):
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,dict):
            for k in sorted(v,key=str):
                visit(k)
                visit(v[k])
        elif isinstance(v,(list,tuple)):
            for a in v:
                visit(a)
        elif isinstance(v,(torch.Tensor,np.ndarray)):
            a=np.asarray(v)
            h.update(str((a.shape,a.dtype)).encode())
            h.update(a.tobytes())
        else:
            h.update(repr(v).encode()+b"\0")
    visit(x)
    return h.hexdigest()


def advance(e,j):
    angle=.35+j*.025
    return e.step(.84*np.array([np.cos(angle),np.sin(angle)]))


def tail(e,u):
    if (e._plant.steps,u.cursor)!=(9,1) or not 0<e._plant.poll.query_rem_s<.5:
        raise ValueError("wrong cut")
    flight=[digest(advance(e,j)) for j in range(9,120)]
    updates=[digest((u.step(),u.snapshot())) for _ in range(3)]
    return [flight,updates]


def audit():
    rows=[]
    with TemporaryDirectory() as folder:
        e=PublicEnv(sigma=2)
        e.reset(seed=21000)
        u=start()
        for j in range(9):
            advance(e,j)
        u.step()
        save(folder,e,u)
        ref=tail(e,u)
        for name in ("resume.pt","previous.pt"):
            if name=="previous.pt":
                save(folder,e,u).write_bytes(b"interrupted")
            out=subprocess.check_output([sys.executable,"-B","-m","v23_fog.bundle",folder],timeout=90)
            source,actual=json.loads(out)
            if source!=name or actual!=ref:
                raise ValueError("replay mismatch")
            rows.append(dict(source=name,frames=len(actual[0]),updates=len(actual[1]),
                             flight=digest(actual[0]),optimizer=digest(actual[1])))
    write_table(Path("experiments/V2.3/E13_bundle/maps.csv"),rows)
    print(rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    if len(sys.argv)==2:
        env,up,src=restore(sys.argv[1])
        print(json.dumps([src,tail(env,up)]))
    else:
        audit()
