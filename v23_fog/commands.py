"""Deterministic replay. Simulator truth is used only after policy inference."""
from .ar_live import torch, queue
from .audit_e37 import ARMS, BASE, ARLearner, cp, make_job, weight_hash, read, DOC, csv, np
from .job import finish, pack, PublicEnv

OUT=DOC.parent/"E40_commands"


@torch.no_grad()
def run(arm):
    job=make_job(arm)
    key=f"D04-{arm}-42"
    root=BASE/arm
    dev,=read(root/"logs"/key/"dev.json")
    state,source=cp.restore(root/"checkpoints"/key,job.identity())
    assert state["steps"]==dev["steps"]==12000 and source=="resume.pt"
    learner=ARLearner(job)
    learner.restore(state["learner"],12000)
    model=learner.actor.eval()
    assert weight_hash(model)==dev["actor_sha256"]
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    ref=np.array([r["path_m"] for r in dev["rows"]])
    assert ref.shape==(50,601,2) and not ref[:,0].any()
    nodes=np.stack([e._plant._targets for e in envs])
    need=np.stack([e._plant._required_s for e in envs])
    assert nodes.shape==(50,20,2)
    left=np.empty((50,601,20))
    left[:,0]=need
    actions=np.empty((50,600,2))
    rewards=np.zeros(50)
    for t in range(600):
        a=model.act(pack(frames,"cuda"))[0].cpu().numpy()
        actions[:,t]=a
        for i,e in enumerate(envs):
            frames[i],r,term,trunc=e.step(a[i])
            rewards[i]+=r
            p=e._plant
            if (term or trunc)!=(t==599) or not np.array_equal(p.pos,ref[i,t+1]):
                raise ValueError((arm,i,t))
            left[i,t+1]=np.where(p.discovered,p.left_s,p._required_s)
    assert np.isfinite(actions).all() and np.isfinite(left).all()
    assert left.min()>=-1e-8 and np.diff(left,axis=1).max()<=1e-8
    rows=[]
    for i,e in enumerate(envs):
        r=finish(e._plant,rewards[i])
        orig=dev["rows"][i]
        for name in ("map_seed","map_hashes","reason","success","full","collected_nodes","service_fraction","r_train"):
            assert r[name]==orig[name],name
        assert abs(1-left[i,-1].sum()/need[i].sum()-r["service_fraction"])<1e-7
        x,y=ref[i,:-1].T
        north=y>=3995
        corner=north&(x>=3995)
        v=actions[i]
        tail=v[-120:]
        rows.append(dict(seed=23000+i,arm=arm,n=int(north.sum()),up=int((v[north,1]>0).sum()),
                         c=int(corner.sum()),both=int((v[corner]>0).all(1).sum()),
                         dx=tail[:,0].mean(),dy=tail[:,1].mean(),
                         norm=np.linalg.norm(tail,axis=1).mean()))
    np.savez_compressed(root/"replay40.npz",nodes=nodes,left=left,pos=ref,actions=actions)
    print(arm,[sum(r[k] for r in rows) for k in ("n","up","c","both")],
          [float(np.mean([r[k] for r in rows])) for k in ("dx","dy","norm")])
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        rows=[r for arm in ARMS for r in run(arm)]
        with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

