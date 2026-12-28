"""Within-state clock removal, leaving ages and physical time unchanged."""
from .signal85 import (BASE,CACHE,ARMS,make_job,cp,ARLearner,weight_hash,read,DOC,
                       torch,queue,pack,PublicEnv,np)
from .retire120 import Pending,read as table
from .repeat115 import OUT as PREV,trajectory
from .bearing113 import save

OUT=PREV.parent/"E124_clock"


@torch.no_grad()
def evaluate(arm):
    root=BASE/arm
    key=f"D04-{arm}-42"
    job=make_job(arm)
    state,source=cp.restore(root/"checkpoints"/key,job.identity())
    assert state["steps"]==12000 and state["status"]=="finished" and source=="resume.pt"
    learner=ARLearner(job)
    learner.restore(state["learner"],12000)
    model=learner.actor.eval()
    digest=weight_hash(model)
    ref=read(CACHE/arm/"sigma0.json")
    assert digest==ref["digest"]==read(DOC/"evidence.json")[arm]["actor"]
    with np.load(CACHE/arm/"sigma0.npz") as f:
        pos,a,end=f["pos"],f["actions"],f["end"]
    assert np.all(end==600)
    envs=[PublicEnv(split="dev") for i in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    rows=[dict(seed=23000+i,axis=k,n=0,total=0.,outward=0,turned=0,hit=0,
               still_axis=0,original=0.,masked=0.) for i in range(50) for k in range(2)]
    for t in range(600):
        batch=pack(frames,"cuda")
        u,mu,_,_=model.act(batch)
        actual=u.cpu().numpy()
        assert np.array_equal(actual,a[:,t])
        if (pos[:,t]==4000).any():
            own=batch.own.clone()
            own[:,5]=0
            alt=model.act(batch._replace(own=own))[0].cpu().numpy()
            assert np.isfinite(alt).all()
            raw=mu.cpu().numpy()
        for i,e in enumerate(envs):
            p=e._plant
            if (p.pos==4000).any() and trajectory(p.pos,p.vel,actual[i])[3]:
                _,path,_,other=trajectory(p.pos,p.vel,alt[i])
                for k in np.flatnonzero(p.pos==4000):
                    r=rows[2*i+k]
                    r["n"]+=1
                    r["total"]+=float(raw[i,k])
                    r["outward"]+=int(actual[i,k]>0)
                    r["turned"]+=int(actual[i,k]>0>=alt[i,k])
                    r["hit"]+=int(other)
                    r["still_axis"]+=int(path[-1,k]==4000)
                    r["original"]+=float(actual[i,k])
                    r["masked"]+=float(alt[i,k])
            frames[i],_,_,_=e.step(actual[i])
            assert np.array_equal(p.pos,pos[i,t+1])
    assert weight_hash(model)==digest
    for r,b in zip(rows,table(PREV.parent/"E123_own"),strict=True):
        assert all(r[k]==int(b[k]) for k in ("seed","axis","n"))
        assert r["outward"]==int(b["total_pos"]) and abs(r["total"]-float(b["total"]))<1e-4
    for k in range(2):
        print(k,{key:sum(r[key] for r in rows[k::2]) for key in list(rows[0])[2:]})
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        save(evaluate("persistent"),OUT)
