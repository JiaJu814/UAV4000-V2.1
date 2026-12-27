"""Frozen component swaps on the recorded E65 inputs."""
from .trunk67 import ARMS, BASE, DOC, cp, make_job, read, weight_hash, csv, np
from .job import pack, PublicEnv
from .ar_live import torch, queue

OUT=DOC.parent/"E68_factor"
INIT="4113ac754612e5acd960c83235b43713f0a340ccc5ccdc3fc2211f6378dd41ea"


def factors(x,initial,model):
    def mu(m,h):
        return torch.lerp(m.mean(h),m.far(h),x.own[:,:2])[:,1]
    a,b=initial.trunk(x),model.trunk(x)
    vals=torch.stack([mu(m,h) for h in (a,b) for m in (initial,model)],1)
    assert torch.equal(vals[:,3],model(x)[0][:,1]) and torch.isfinite(vals).all()
    return vals.cpu().double().numpy()


def split(v):
    a,b,c,d=v
    trunk=.5*((c-a)+(d-b))
    heads=.5*((b-a)+(d-c))
    assert abs(trunk+heads-(d-a))<1e-10
    return dict(initial=a,new_heads=b,new_trunk=c,final=d,trunk=trunk,heads=heads)


def models(arm):
    root=BASE/arm
    job=make_job(arm)
    s,source=cp.restore(root/"checkpoints"/f"D04-{arm}-42",job.identity())
    assert source=="resume.pt" and s["status"]=="finished" and s["steps"]==12000
    _,learner=job.components()
    _,old=job.components()
    initial=old.actor.eval()
    assert weight_hash(initial)==weight_hash(learner.actor)==INIT
    learner.restore(s["learner"],12000)
    model=learner.actor.eval()
    h=read(DOC/"evidence.json")[arm]["actor"]
    assert weight_hash(model)==h
    return initial,model,h


@torch.no_grad()
def run(arm):
    initial,model,h=models(arm)
    with np.load(BASE/arm/"replay65.npz") as d:
        pos,actions=d["pos"],d["actions"]
    assert pos.shape==(50,601,2) and actions.shape==(50,600,2)
    assert np.isfinite(pos).all() and np.isfinite(actions).all()
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    entered=set()
    rows=[]
    for t in range(600):
        x=pack(frames,"cuda")
        a=model.act(x)[0].cpu().numpy()
        assert np.array_equal(a,actions[:,t])
        v=None
        for i,e in enumerate(envs):
            assert np.array_equal(e._plant.pos,pos[i,t])
            for stage,flag in (("start",t==0),("entry",i not in entered and pos[i,t,1]>=3995),("end",t==599)):
                if flag:
                    if v is None:
                        v=factors(x,initial,model)
                    if stage=="entry":
                        entered.add(i)
                    rows.append(dict(seed=23000+i,arm=arm,stage=stage,tick=t,**split(v[i])))
            frames[i],_,term,trunc=e.step(a[i])
            assert (term or trunc)==(t==599) and np.array_equal(e._plant.pos,pos[i,t+1])
    assert len(rows)==150 and weight_hash(model)==h and weight_hash(initial)==INIT
    for stage in ("start","entry","end"):
        sub=[r for r in rows if r["stage"]==stage]
        print(arm,stage,[(round(float(np.mean([r[k] for r in sub])),5),int(sum(r[k]>0 for r in sub)))
                          for k in list(rows[0])[4:]],flush=True)
    return rows


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with queue.exclusive():
        rows=[r for arm in ARMS for r in run(arm)]
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
