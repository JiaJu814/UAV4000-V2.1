"""Closed-loop D04 noise audit. Only public observations reach the frozen actor."""
import json
from .audit_e126 import ARMS, BASE, ARLearner, cp, make_job, weight_hash, read, DOC, csv, np
from .ar_live import torch, queue
from .job import finish, pack, PublicEnv
from .radio_availability import locate
from .clip_audit import approach

OUT=DOC.parent/"E132_noise"
CACHE=BASE.parent/"E132"


@torch.no_grad()
def condition(arm,sigma):
    folder=CACHE/arm
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"sigma{sigma}.json"
    root=BASE/arm
    key=f"D04-{arm}-42"
    job=make_job(arm)
    state,source=cp.restore(root/"checkpoints"/key,job.identity())
    assert state["steps"]==12000 and state["status"]=="finished" and source=="resume.pt"
    learner=ARLearner(job)
    learner.restore(state["learner"],12000)
    model=learner.actor.eval()
    digest=weight_hash(model)
    dev,=read(root/"logs"/key/"dev.json")
    assert digest==dev["actor_sha256"]==read(DOC/"evidence.json")[arm]["actor"]
    if path.exists():
        result=read(path)
        assert result["digest"]==digest and len(result["rows"])==50
        return result
    envs=[PublicEnv(split="dev",sigma=sigma) for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    with np.load(root/"replay126.npz") as f:
        ref=dict(f)
    p=np.zeros_like(ref["pos"])
    l=np.zeros_like(ref["left"])
    a=np.zeros_like(ref["actions"])
    rewards=np.zeros(50)
    end=np.zeros(50,dtype=int)
    hits={}
    for i,e in enumerate(envs):
        assert np.array_equal(e._plant._targets,ref["nodes"][i])
        l[i,0]=e._plant._required_s
        assert np.array_equal(l[i,0],ref["left"][i,0])
    for t in range(1,601):
        a[:,t-1]=model.act(pack(frames,"cuda"))[0].cpu().numpy()
        if not sigma:
            assert np.array_equal(a[:,t-1],ref["actions"][:,t-1])
        for i,e in enumerate(envs):
            if end[i]:
                continue
            frames[i],r,term,trunc=e.step(a[i,t-1])
            rewards[i]+=r
            plant=e._plant
            p[i,t]=plant.pos
            l[i,t]=np.where(plant.discovered,plant.left_s,plant._required_s)
            if not sigma:
                assert np.array_equal(p[i,t],ref["pos"][i,t]) and np.array_equal(l[i,t],ref["left"][i,t])
            if term or trunc:
                end[i]=t
            for j,h in enumerate(plant.radio.history):
                k=len(h)
                if k and (i,j,k) not in hits:
                    hits[i,j,k]=(t,int(l[i,t,j]>1e-8 and not end[i]),tuple(h))
    assert end.min()>0 and weight_hash(model)==digest
    assert all(np.isfinite(x).all() for x in (p,a,l,rewards))
    rows=[]
    scores=[]
    for i,e in enumerate(envs):
        r=finish(e._plant,rewards[i])
        seed=23000+i
        assert r["map_seed"]==seed and r["map_hashes"]==dev["rows"][i]["map_hashes"]
        m=int(end[i])
        assert np.diff(l[i,:m+1],axis=0).max()<=1e-8 and l[i,:m+1].min()>=-1e-8
        assert abs(1-l[i,m].sum()/l[i,0].sum()-r["service_fraction"])<1e-7
        meters,seconds=approach(p[i,:m+1],ref["nodes"][i],l[i,:m+1])
        row=dict(seed=seed,arm=arm,sigma=sigma,steps=m,reason=r["reason"],win=int(r["success"]),
                 full=int(r["full"]),found=r["found_nodes"],done=r["collected_nodes"],
                 service=100*r["service_fraction"],kJ=r["total_energy_j"]/1000,
                 edge=100*(np.minimum(p[i,1:m+1],4000-p[i,1:m+1]).min(1)<=5).mean(),
                 meters=meters,seconds=seconds)
        for k in range(1,5):
            group=[hits[i,j,k] for j in range(20) if (i,j,k) in hits]
            row[f"seen{k}"]=len(group)
            row[f"open{k}"]=sum(v[1] for v in group)
        assert row["seen1"]==row["found"]
        for j in range(20):
            if (i,j,4) in hits:
                tick,pending,h=hits[i,j,4]
                est=locate(h)
                error=None if est is None else float(np.linalg.norm(est-ref["nodes"][i,j]))
                scores.append(dict(seed=seed,node=j+1,tick=tick,pending=pending,error=error))
        rows.append(row)
    result=dict(rows=rows,scores=scores,digest=digest)
    np.savez_compressed(folder/f"sigma{sigma}.npz",pos=p,left=l,actions=a,end=end)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(path)
    return result


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    summary=[]
    with queue.exclusive():
        for arm in ARMS:
            for sigma in (0,2,5):
                result=condition(arm,sigma)
                group=result["rows"]
                assert [(r["seed"],r["arm"],r["sigma"]) for r in group]==[(i,arm,sigma) for i in range(23000,23050)]
                if not sigma:
                    ref=group
                errors=[s["error"] for s in result["scores"] if s["error"] is not None]
                diff=np.array([r["done"]-b["done"] for r,b in zip(group,ref,strict=True)])
                def total(k):
                    return sum(r[k] for r in group)
                s=dict(arm=arm,sigma=sigma,better=int((diff>0).sum()),worse=int((diff<0).sum()),
                       valid=len(errors),close=sum(v<=100 for v in errors),
                       median=np.median(errors) if errors else "",p95=np.percentile(errors,95) if errors else "",
                       approach=total("meters")/total("seconds") if total("seconds") else "")
                for k in ("win","full","steps","seen1","open1","seen2","open2","seen3","open3","seen4","open4"):
                    s[k]=total(k)
                for k in ("found","done","service","edge","kJ"):
                    s[k]=total(k)/50
                assert len(result["scores"])==s["seen4"]
                print(arm,sigma,set(r["reason"] for r in group),[round(float(v),4) if v!="" else v
                      for v in list(s.values())[2:]],flush=True)
                rows.extend(group)
                summary.append(s)
    for name,data in (("pairs",rows),("noise",summary)):
        with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=data[0])
            w.writeheader()
            w.writerows(data)


if __name__=="__main__":
    main()
