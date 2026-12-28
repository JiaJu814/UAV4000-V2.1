"""Paired sampling inference. Simulator truth is used only after policy inference."""
from .ar_live import torch, queue
from .audit_e126 import ARMS, BASE, ARLearner, cp, make_job, weight_hash, read, DOC, csv, np
from .job import finish, pack, PublicEnv




from .context import Context
from .bearing113 import read as table,save
from .slow74 import geometry

OUT=DOC.parent/"E129_sample"


def stats(p):
    span,arc,loop=geometry(p)
    return dict(far_pct=100*(p[1:].max(axis=1)>=3995).mean(),stall=int(span[-1]<=5),
                loop=int(loop.any()),tail_m=arc[-1])


@torch.no_grad()
def run(arm,out=OUT,rho=None):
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
    for e in envs:
        e._plant.audit=True
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    context=Context(job.rho if rho is None else rho,42,"cuda")
    refs=[r for r in table(DOC) if r["arm"]==arm]
    assert state["status"]=="finished" and len(refs)==50
    with np.load(root/"replay126.npz") as f:
        ref=f["pos"]
        for i,e in enumerate(envs):
            assert np.array_equal(e._plant._targets,f["nodes"][i])
            assert np.array_equal(e._plant._required_s,f["left"][i,0])
    pos=np.zeros_like(ref)
    actions=np.zeros((50,600,2))
    rewards=np.zeros(50)
    end=np.zeros(50,int)
    for t in range(600):
        reset=torch.full((50,),t==0,dtype=torch.bool,device="cuda")
        u=context.sample(model,pack(frames,"cuda"),reset)[0].cpu().numpy()
        if t==0 and rho is not None:
            with np.load(BASE.parent/"E129"/(arm+".npz")) as original:
                assert np.array_equal(original["actions"][:,0],u)
        actions[:,t]=u
        for i,e in enumerate(envs):
            if not end[i]:
                frames[i],r,term,trunc=e.step(u[i])
                rewards[i]+=r
                if term or trunc:
                    end[i]=t+1
            pos[i,t+1]=e._plant.pos
    assert np.isfinite(pos).all() and np.isfinite(actions).all() and end.min()>=120
    assert weight_hash(model)==dev["actor_sha256"]
    rows=[]
    for i,e in enumerate(envs):
        b=refs[i]
        r=finish(e._plant,rewards[i])
        assert int(b["seed"])==r["map_seed"]==23000+i
        assert r["map_hashes"]==dev["rows"][i]["map_hashes"]
        old=stats(ref[i])
        old.update({k:int(b[k]) for k in ("walls","found","nodes","win")})
        now=stats(pos[i,:end[i]+1])
        now.update(walls=e._plant.stats.walls,found=r["found_nodes"],nodes=r["collected_nodes"],win=int(r["success"]))
        rows.append(dict(seed=23000+i,arm=arm,steps=end[i],**{"ref_"+k:v for k,v in old.items()},**now))
    dest=BASE.parent/out.name.split("_")[0]
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/(arm+".npz"),pos=pos,actions=actions,end=end)
    print(arm,end.min())
    for k in now:
        print(k,*[round(float(np.mean([r[p+k] for r in rows])),4) for p in ("ref_","")],
              sum(int(r[k]<r["ref_"+k]) for r in rows),sum(int(r[k]>r["ref_"+k]) for r in rows),flush=True)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        save([r for arm in ARMS for r in run(arm)],OUT)
