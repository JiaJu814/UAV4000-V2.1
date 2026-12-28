"""Closed-loop public signal replacement for completed E83 pilots."""
from .signal85 import (BASE,CACHE,ARMS,make_job,cp,ARLearner,weight_hash,read,DOC,
                       torch,queue,pack,PublicEnv,np)
from .signal_use import ConstantSignal
from .repeat115 import OUT as PREV,trajectory
from .bearing113 import save

OUT=PREV.parent/"E117_closed"


@torch.no_grad()
def evaluate(arm,mask_type=ConstantSignal):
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
    with np.load(root/"replay83.npz") as f:
        targets,need=f["nodes"],f["left"][:,0]
    for e in envs:
        e._plant.audit=True
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    for i,e in enumerate(envs):
        assert np.array_equal(targets[i],e._plant._targets)
        assert np.array_equal(need[i],e._plant._required_s)
    mask=mask_type()
    peak=np.zeros(50)
    walls=np.zeros(50,int)
    v=np.zeros((50,2))
    for t in range(600):
        masked=[mask(i,t,f) for i,f in enumerate(frames)]
        if hasattr(mask,"audit"):
            mask.audit(envs,masked)
        u=model.act(pack(masked,"cuda"))[0].cpu().numpy()
        assert np.isfinite(u).all()
        for i,e in enumerate(envs):
            _,path,v[i],hit=trajectory(pos[i,t],v[i],a[i,t])
            assert np.array_equal(path[-1],pos[i,t+1])
            walls[i]+=int(hit)
            if e._plant.done:
                continue
            if not mask.first[i]:
                assert np.array_equal(u[i],a[i,t])
            frames[i],_,_,_=e.step(u[i])
            gap=np.linalg.norm(e._plant.pos-pos[i,t+1])
            assert np.isfinite(gap)
            peak[i]=max(peak[i],gap)
    assert weight_hash(model)==digest
    rows=[]
    for i,e in enumerate(envs):
        p=e._plant
        assert p.done
        b=ref["rows"][i]
        r=p._info(p.visible())
        rows.append(dict(seed=23000+i,arm=arm,first=mask.first[i],peak_m=peak[i],
                         wall0=walls[i],wall1=p.stats.walls,found0=b["found"],found1=r["found_nodes"],
                         done0=b["done"],done1=r["collected_nodes"],win0=int(b["win"]),win1=int(r["success"])))
    print(arm,np.median(peak),max(peak),[sum(r[k] for r in rows) for k in list(rows[0])[4:]])
    for k in ("found","done"):
        print(k,np.unique([r[k+"1"]-r[k+"0"] for r in rows],return_counts=True),flush=True)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        save([r for arm in ARMS for r in evaluate(arm)],OUT)
