"""Offline restore check using real E65 states. Never dispatch a training job."""
from hashlib import sha256
import csv
from .axis_live import TemporaryDirectory, BASE, ARMS, make_job, torch, cp, equal, queue, digest
from .ar_live import planned,resumable
from .job import weight_hash
from .audit_e65 import DOC


def test_control(arm):
    entry=dict(attempt=1,steps=2016,checkpoint=2016,planned_session="s")
    state=dict(jobs={"j":entry},session="s",state="paused",experiment=f"V2.3-E65-{arm}")
    assert planned(state,entry,False)==(arm=="independent")
    assert resumable(state,"j",False)==(arm=="independent")
    assert not resumable(state,"j",True)
    entry["blocked"]=True
    assert not resumable(state,"j",False)


def run(arm):
    test_control(arm)
    job=make_job(arm)
    path=BASE/arm/"checkpoints"/f"D04-{arm}-42"/"previous.pt"
    before=sha256(path.read_bytes()).digest()

    def load(s,step):
        f,l=job.components()
        f.restore(s["flights"])
        l.restore(s["learner"],step)
        return f,l

    def snapshot(f,l):
        return dict(flights=f.snapshot(),learner=l.snapshot())

    def original():
        s=cp.read_file(path,job.identity())
        assert s["steps"]==10000
        return load(s,10000)

    a,x=original()
    b,y=original()
    h=weight_hash(x.actor)
    for t in (10000,10016):
        assert equal(a.tick(x,t),b.tick(y,t))
        assert x.updates==y.updates==500 and len(x.pending)==len(y.pending)==(t-10000)//16+1
        assert weight_hash(x.actor)==weight_hash(y.actor)==h
        assert digest(a.snapshot())==digest(b.snapshot()) and equal(x.snapshot(),y.snapshot())
        yield dict(seed=42,arm=arm,step=t+16,matched=1,updates=x.updates,pending=len(x.pending))
        if t==10000:
            with TemporaryDirectory() as tmp:
                cp.save(tmp,job.identity(),snapshot(b,y))
                s,source=cp.restore(tmp,job.identity())
                assert source=="resume.pt"
                b,y=load(s,t+16)
                assert digest(a.snapshot())==digest(b.snapshot()) and equal(x.snapshot(),y.snapshot())
    assert before==sha256(path.read_bytes()).digest()


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with queue.exclusive():
        rows=[r for arm in ARMS for r in run(arm)]
    print(rows)
    with (DOC.parent/"E66_restore"/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
