"""Within-state public signal replacement for completed E83 pilots."""
from .signal85 import (BASE,CACHE,ARMS,make_job,cp,ARLearner,weight_hash,read,DOC,
                       torch,queue,pack,PublicEnv,np)
from .signal_use import ConstantSignal
from .repeat115 import OUT as PREV,trajectory
from .bearing113 import save

OUT=PREV.parent/"E116_value"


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
    rows=[dict(arm=arm,seed=23000+i,n=0,changed=0,actual=0,constant=0,
               gain_m=0.,abs_m=0.,peak_m=0.) for i in range(50)]
    mask=ConstantSignal()
    seen=np.zeros((50,20),bool)
    for t in range(600):
        actual=model.act(pack(frames,"cuda"))[0].cpu().numpy()
        assert np.array_equal(actual,a[:,t]),(arm,t)
        known=np.array([f.radio[:,0,4]>0 for f in frames])
        fresh=known&~seen
        seen|=known
        if fresh.any():
            masked=[mask(i,t,f) for i,f in enumerate(frames)]
            alt=model.act(pack(masked,"cuda"))[0].cpu().numpy()
            for i,n in zip(*np.nonzero(fresh)):
                p=envs[i]._plant
                if p.left_s[n]<=1e-8:
                    continue
                r=rows[i]
                _,path,_,_=trajectory(p.pos,p.vel,alt[i])
                x=p._targets[n]
                d=np.linalg.norm(x-p.pos)
                real=d-np.linalg.norm(x-pos[i,t+1])
                other=d-np.linalg.norm(x-path[-1])
                r["n"]+=1
                r["changed"]+=int(not np.array_equal(actual[i],alt[i]))
                r["actual"]+=int(real>1e-7)
                r["constant"]+=int(other>1e-7)
                r["gain_m"]+=real-other
                r["abs_m"]+=abs(real-other)
                r["peak_m"]=max(r["peak_m"],abs(real-other))
        for i,env in enumerate(envs):
            frames[i],_,term,trunc=env.step(actual[i])
            assert np.array_equal(env._plant.pos,pos[i,t+1]) and (term or trunc)==(t==599)
    assert weight_hash(model)==digest
    for r,b in zip(rows,ref["rows"],strict=True):
        assert r["n"]==b["open1"] and r["seed"]==b["seed"]
    print(arm,[sum(r[k] for r in rows) for k in list(rows[0])[2:-1]],max(r["peak_m"] for r in rows),flush=True)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        save([r for arm in ARMS for r in evaluate(arm)],OUT)
