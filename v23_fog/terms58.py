"""Frozen paired evaluation on E57 frames. No new rollout decisions."""
from .audit_e57 import ARMS, BASE, ARLearner, cp, make_job, weight_hash, read, DOC, csv, np
from .job import pack, PublicEnv
from .ar_live import torch, queue
from .ar_update import ARPolicy

OUT=DOC.parent/"E58_edge_terms"


def masks(p):
    x,y=p.T
    north=y>=3995
    before=np.cumsum(north)==0
    return {"approach":before&(y>=3400),"north":north,"corner":north&(x>=3995)}


@torch.no_grad()
def run(arm):
    root=BASE/arm
    key=f"D04-{arm}-42"
    job=make_job(arm)
    state,source=cp.restore(root/"checkpoints"/key,job.identity())
    assert source=="resume.pt" and state["steps"]==12000 and state["status"]=="finished"
    learner=ARLearner(job)
    learner.restore(state["learner"],12000)
    model=learner.actor.eval()
    assert weight_hash(model)==read(DOC/"evidence.json")[arm]["actor"]
    with np.load(root/"replay57.npz") as d:
        pos,actions=d["pos"],d["actions"]
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=i+23000) for i,e in enumerate(envs)]
    core=np.empty_like(actions)
    assert actions.shape==(50,600,2)
    for t in range(600):
        x=pack(frames,"cuda")
        a=model.act(x)[0].cpu().numpy()
        assert np.array_equal(a,actions[:,t])
        core[:,t]=ARPolicy.forward(model,x)[0].tanh().cpu().numpy()
        for i,e in enumerate(envs):
            frames[i],_,term,trunc=e.step(a[i])
            assert (term or trunc)==(t==599) and np.array_equal(e._plant.pos,pos[i,t+1])
    assert np.isfinite(core).all() and np.isfinite(actions).all()
    for i,p in enumerate(pos):
        for zone,m in masks(p[:-1]).items():
            a,b=actions[i,m,1],core[i,m,1]
            yield dict(seed=i+23000,arm=arm,zone=zone,n=int(m.sum()),
                       north=int((a>0).sum()),core_north=int((b>0).sum()),
                       flip=int(((a>0)!=(b>0)).sum()),stronger=int((a>b).sum()),
                       weaker=int((a<b).sum()),sum_y=a.sum(),sum_core=b.sum())


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        rows=[r for arm in ARMS for r in run(arm)]
    for arm in ARMS:
        for zone in ("approach","north","corner"):
            subset=[r for r in rows if r["arm"]==arm and r["zone"]==zone]
            print(arm,zone,*[round(float(sum(r[k] for r in subset)),5) for k in list(rows[0])[3:]])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
