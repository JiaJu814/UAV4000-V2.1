"""Node-block sensitivity at fixed public development states."""
from . import audit_e65, audit_e73
from .trunk67 import PublicEnv, pack, torch, queue, np, csv, weight_hash, read

OUT=audit_e73.DOC.parent/"E76_swap"
TICKS=(0,120,300,480,599)


def measure(model,x):
    y=x._replace(nodes=x.nodes.roll(1,0))
    h=model.trunk(x)
    pool=model.trunk[0].pool
    def diff(a,b):
        return (a-b).flatten(1).double().norm(dim=1)
    d=dict(nodes=diff(x.nodes,y.nodes),pool=diff(pool(x.nodes),pool(y.nodes)),
           hidden=diff(h,model.trunk(y)),saturation=(h.abs()>=.99).float().mean(1),
           response=diff(model(x)[0],model(y)[0]))
    return {k:v.cpu().numpy() for k,v in d.items()}


def replay(src,arm,fn):
    root=src.BASE/arm
    exp=root.parent.name
    job=src.make_job(arm)
    s,source=src.cp.restore(root/"checkpoints"/f"D04-{arm}-42",job.identity())
    assert source=="resume.pt" and s["status"]=="finished" and s["steps"]==12000
    _,learner=job.components()
    learner.restore(s["learner"],12000)
    model=learner.actor.eval()
    digest=read(src.DOC/"evidence.json")[arm]["actor"]
    assert weight_hash(model)==digest
    with np.load(root/("replay"+exp[1:]+".npz")) as f:
        p,a=f["pos"],f["actions"]
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    rows=[]
    with torch.no_grad():
        for t in range(600):
            x=pack(frames,"cuda")
            assert np.array_equal(model.act(x)[0].cpu().numpy(),a[:,t])
            if t in TICKS:
                d=fn(model,x)
                assert all(np.isfinite(v).all() for v in d.values())
                for i in range(50):
                    rows.append(dict(exp=exp,arm=arm,t=t,seed=23000+i,**{k:v[i] for k,v in d.items()}))
            for i,e in enumerate(envs):
                assert np.array_equal(e._plant.pos,p[i,t])
                frames[i],_,term,trunc=e.step(a[i,t])
                assert (term or trunc)==(t==599) and np.array_equal(e._plant.pos,p[i,t+1])
    assert weight_hash(model)==digest
    return rows


def run(fn,out):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows=[]
    with queue.exclusive():
        for arm in audit_e65.ARMS:
            for src in (audit_e65,audit_e73):
                group=replay(src,arm,fn)
                sub=[r for r in group if r["nodes"]>0]
                print(arm,src.BASE.name,len(sub),{k:float(np.mean([r[k] for r in sub]))
                      for k in list(group[0])[4:]},flush=True)
                rows.extend(group)
    assert len(rows)==1000
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run(measure,OUT)
