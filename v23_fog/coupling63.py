"""First-order mean-head geometry, fixed evaluation paths, no optimizer."""
from . import audit_e37, audit_e57
from .slide59 import ARMS, BASE, DOC, csv, np, load
from .job import pack, PublicEnv, weight_hash
from .ar_live import torch, queue
from .edge_head import proximity

OUT=DOC.parent/"E63_coupling"


def cosine(x,y):
    v=np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
    assert np.isfinite(v) and abs(v)<=1+1e-10
    return v


def run(mod,arm,file):
    exp=mod.BASE.name
    root=mod.BASE/arm
    job=mod.make_job(arm)
    state,source=mod.cp.restore(root/"checkpoints"/f"D04-{arm}-42",job.identity())
    assert source=="resume.pt" and state["status"]=="finished" and state["steps"]==12000
    learner=mod.ARLearner(job)
    learner.restore(state["learner"],12000)
    model=learner.actor.eval()
    digest=mod.read(mod.DOC/"evidence.json")[arm]["actor"]
    assert weight_hash(model)==digest
    records,p,_,_=load(arm,exp,file)
    with np.load(root/file) as data:
        actions=data["actions"]
    envs=[PublicEnv(split="dev") for _ in records]
    frames=[e.reset(seed=r["map_seed"]) for e,r in zip(envs,records)]
    assert np.all((p[:,:-1,1]>=3995).any(1))
    first=(p[:,:-1,1]>=3995).argmax(1)
    extra=mod is audit_e57
    params=[model.mean.weight,model.mean.bias]+([model.edge] if extra else [])
    feats=[]
    for t in range(600):
        x=pack(frames,"cuda")
        with torch.no_grad():
            a=model.act(x)[0].cpu().numpy()
            assert np.isfinite(a).all() and np.array_equal(a,actions[:,t])
            h=model.trunk(x)
            parts=[h,torch.ones_like(h[:,:1])]
            if extra:
                parts.append(proximity(x.own))
            f=torch.cat(parts,dim=1)
            feats.append(f.cpu().numpy().astype(float))
        if t in (0,first[0],599):
            g=torch.autograd.grad(model(x)[0][0,1],params)
            real=torch.cat([v[1].reshape(-1) for v in g])
            assert torch.allclose(real,f[0],atol=1e-6,rtol=0)
            assert all(not v[0].any() for v in g)
        for i,e in enumerate(envs):
            frames[i],_,term,trunc=e.step(a[i])
            assert (term or trunc)==(t==599) and np.array_equal(e._plant.pos,p[i,t+1])
    assert weight_hash(model)==digest and np.isfinite(feats).all()
    for i,t in enumerate(first):
        for stage,k in (("entry",t),("end",599)):
            x,y=feats[0][i],feats[k][i]
            yield dict(seed=i+23000,arm=arm,exp=exp,stage=stage,tick=k,
                       cosine=cosine(x,y),core=cosine(x[:129],y[:129]))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            for mod,file in ((audit_e37,"replay40.npz"),(audit_e57,"replay57.npz")):
                rows.extend(run(mod,arm,file))
                for stage in ("entry","end"):
                    sub=[r for r in rows[-100:] if r["stage"]==stage]
                    print(arm,mod.BASE.name,stage,sum(r["cosine"]>0 for r in sub),
                          *[round(float(np.mean([r[k] for r in sub])),6) for k in ("cosine","core")],flush=True)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
