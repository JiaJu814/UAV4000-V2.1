"""In-process interrupted flight vs uninterrupted flight, CPU only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .check_signal import write_table
from .checkpoint import save,restore,snapshot
from .public import PublicEnv
from .signal import SIGMAS


def equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,(tuple,list)):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    a,b=np.asarray(x),np.asarray(y)
    if a.dtype.hasobject:
        return x==y
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()


def audit(seed,sigma):
    a=PublicEnv(sigma=sigma)
    a.reset(seed=seed)
    b=None
    for j in range(120):
        u=.84*np.array([np.cos(.35+j*.025),np.sin(.35+j*.025)])
        frame=a.step(u)
        p=a._plant
        if b is not None:
            assert equal(frame,b.step(u)),(seed,sigma,j)
        elif p.radio.last>=0 and 0<p.poll.query_rem_s<.5:
            cut=j+1
            pending=p.poll.query_rem_s
            with TemporaryDirectory() as folder:
                save(folder,a)
                b,obs,source=restore(folder,seed=seed,sigma=sigma)
            assert source=="resume.pt" and equal(frame[0],obs)
            assert equal(snapshot(a),snapshot(b))
    assert b and cut<120 and equal(snapshot(a),snapshot(b))
    return dict(seed=seed,sigma=sigma,cut=cut,pending=pending,matched=120-cut,
                found=int(p.discovered.sum()),rx_s=p.rx_s)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    rows=[audit(i,s) for i in range(21000,21005) for s in SIGMAS]
    write_table(Path("experiments/V2.3/E09_restore/maps.csv"),rows)
    print(rows[0],sum(r["matched"] for r in rows))
