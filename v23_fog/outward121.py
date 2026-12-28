"""Original and counterfactual commands at identical observed boundary states."""
from .signal85 import (BASE,CACHE,ARMS,make_job,cp,ARLearner,weight_hash,read,DOC,
                       torch,queue,pack,PublicEnv,np)
from .retire120 import Pending,read as table
from .repeat115 import OUT as PREV,trajectory
from .bearing113 import save

OUT=PREV.parent/"E121_outward"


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
    mask=Pending()
    rows=[dict(seed=23000+i,wall=0,on_edge=0,entry=0,original_out=0,alt_out=0,
               original_in=0,alt_in=0,alt_hit=0,alt_entry=0,corner=0,corner_out=0,corner_alt_out=0,corner_alt_hit=0,normal_sum=0.,alt_sum=0.) for i in range(50)]
    for t in range(600):
        actual=model.act(pack(frames,"cuda"))[0].cpu().numpy()
        assert np.array_equal(actual,a[:,t])
        alt=model.act(pack([mask(i,t,f) for i,f in enumerate(frames)],"cuda"))[0].cpu().numpy()
        for i,e in enumerate(envs):
            p=e._plant
            _,path,_,hit=trajectory(p.pos,p.vel,actual[i])
            assert np.array_equal(path[-1],pos[i,t+1])
            if hit:
                r=rows[i]
                axes=np.flatnonzero((path[1:]==4000).any(axis=0))
                assert len(axes)>0
                entry=int(p.pos.max()<4000)
                _,_,_,other=trajectory(p.pos,p.vel,alt[i])
                r["wall"]+=1
                r["on_edge"]+=1-entry
                r["entry"]+=entry
                r["alt_hit"]+=int(other)
                r["alt_entry"]+=entry*int(other)
                if len(axes)==2:
                    r["corner"]+=1
                    r["corner_out"]+=int((actual[i]>0).all())
                    r["corner_alt_out"]+=int((alt[i]>0).all())
                    r["corner_alt_hit"]+=int(other)
                else:
                    axis=axes[0]
                    u,v=actual[i,axis],alt[i,axis]
                    r["original_out"]+=int(u>0)
                    r["alt_out"]+=int(v>0)
                    r["original_in"]+=int(u<0)
                    r["alt_in"]+=int(v<0)
                    r["normal_sum"]+=float(u)
                    r["alt_sum"]+=float(v)
            frames[i],_,_,_=e.step(actual[i])
    assert weight_hash(model)==digest
    refs=[r for r in table(PREV.parent/"E120_retire") if r["arm"]==arm]
    for r,b in zip(rows,refs,strict=True):
        assert r["seed"]==int(b["seed"]) and r["wall"]==int(b["wall0"])
    print({k:sum(r[k] for r in rows) for k in list(rows[0])[1:]})
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        save(evaluate("persistent"),OUT)
