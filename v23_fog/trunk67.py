"""Fixed E65 replay, mean sensitivities. Gradients stay in memory."""
from .audit_e65 import ARMS, BASE, DOC, cp, make_job, read, weight_hash, csv, np
from .job import pack, PublicEnv
from .ar_live import torch, queue

OUT=DOC.parent/"E67_trunk"


def gradient(model,x,i):
    params=dict(model.named_parameters())
    g=torch.autograd.grad(model(x)[0][i,1],list(params.values()),allow_unused=True)
    pieces=[(name,v.flatten()) for name,v in zip(params,g) if v is not None]
    assert all(name.startswith(("trunk.","mean.","far.")) or not v.any() for name,v in pieces)
    return {k:torch.cat([v for name,v in pieces if name.startswith(prefix)]).cpu().double()
            for k,prefix in (("trunk","trunk."),("head",("mean.","far.")),("all",""))}


def compare(a,b):
    r={}
    for k,x in a.items():
        y=b[k]
        r[k+"_dot"]=float(x@y)
        r[k+"_cos"]=float((x@y)/(x.norm()*y.norm()))
    assert np.isfinite(list(r.values())).all()
    assert abs(r["all_dot"]-r["trunk_dot"]-r["head_dot"])<1e-9
    r["joint"]=int(r["all_cos"]>0 and r["trunk_dot"]>r["head_dot"])
    return r


def run(arm):
    root=BASE/arm
    job=make_job(arm)
    s,source=cp.restore(root/"checkpoints"/f"D04-{arm}-42",job.identity())
    assert source=="resume.pt" and s["status"]=="finished" and s["steps"]==12000
    _,learner=job.components()
    learner.restore(s["learner"],12000)
    model=learner.actor.eval()
    h=read(DOC/"evidence.json")[arm]["actor"]
    assert weight_hash(model)==h
    with np.load(root/"replay65.npz") as d:
        pos,actions=d["pos"],d["actions"]
    assert pos.shape==(50,601,2) and actions.shape==(50,600,2)
    assert np.isfinite(pos).all() and np.isfinite(actions).all()
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    start=[]
    entry={}
    for t in range(600):
        x=pack(frames,"cuda")
        a=model.act(x)[0].cpu().numpy()
        assert np.array_equal(a,actions[:,t])
        for i,e in enumerate(envs):
            assert np.array_equal(e._plant.pos,pos[i,t])
            if t==0:
                start.append(gradient(model,x,i))
            if i not in entry and pos[i,t,1]>=3995:
                entry[i]=dict(tick=t,**compare(start[i],gradient(model,x,i)))
            frames[i],_,term,trunc=e.step(a[i])
            assert (term or trunc)==(t==599) and np.array_equal(e._plant.pos,pos[i,t+1])
    assert weight_hash(model)==h
    for i in range(50):
        yield dict(seed=23000+i,arm=arm,entered=int(i in entry),**entry.get(i,{}))


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            rows.extend(run(arm))
            sub=[r for r in rows[-50:] if r["entered"]]
            print(arm,len(sub),{k:round(float(np.mean([r[k] for r in sub])),7)
                  for k in sub[0] if k not in ("arm","seed")},flush=True)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=max(rows,key=len))
        w.writeheader()
        w.writerows(rows)
