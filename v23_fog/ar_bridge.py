"""No optimizer. Resume immediately before the true 600-step reset."""
from pathlib import Path
from tempfile import TemporaryDirectory
from .live import cp,FogConfig,torch
from .ar_job import ARJob
from .ablation import save
from .bundle import digest
from .test_update import equal
from v22_fog.networks import weight_hash


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    job=ARJob(FogConfig("bilinear"),quick=True)
    f,l=job.components()
    initial=weight_hash(l.actor)
    for j in range(599):
        if f.tick(l,j*16)!=(None,[]):
            raise ValueError("unexpected episode")
    with TemporaryDirectory() as folder:
        cp.save(folder,job.identity(),dict(f=f.snapshot(),l=l.snapshot(),steps=599*16))
        state,_=cp.restore(folder,job.identity())
        b,k=job.components()
        b.restore(state["f"])
        k.restore(state["l"],state["steps"])
    rows=[]
    for j in range(599,625):
        a,end=f.tick(l,j*16)
        other,end2=b.tick(k,j*16)
        reset=int(f.last[7].sum())
        if (a is not None or other is not None or digest(end)!=digest(end2)
                or len(end)!=(16 if j==599 else 0) or reset!=(16 if j==600 else 0)
                or not all(torch.equal(u,v) for u,v in zip(f.last,b.last))
                or not torch.equal(l.ctx.rng.get_state(),k.ctx.rng.get_state())):
            raise ValueError(("replay divergence",j))
        rows.append(dict(seed=42,tick=j+1,reset=reset,terminal=len(end),matched=16,
                         pending=len(l.pending),updates=l.updates))
    if (l.updates or l.pending or weight_hash(l.actor)!=initial or l.u.opt.state
            or digest(f.snapshot())!=digest(b.snapshot()) or not equal(l.snapshot(),k.snapshot())):
        raise ValueError("final mismatch")
    print(rows[0],rows[1],rows[-1])
    save(Path("experiments/V2.3/E35_bridge"),rows)


if __name__=="__main__":
    run()
