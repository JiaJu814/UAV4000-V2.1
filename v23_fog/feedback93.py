"""Counterfactual replay. Controller sees the new position but receives old policy outputs."""
from .margin91 import (ARMS, BASE, DOC, ARLearner, cp, make_job, weight_hash, read, csv,
                       np, Reflect, queue, torch, PublicEnv, pack, finish)
from .prefix92 import OUT as PREV, CACHE

OUT=DOC.parent/"E93_feedback"


@torch.no_grad()
def compare(arm,ref):
    job=make_job(arm)
    key=f"D04-{arm}-42"
    root=BASE/arm
    state,source=cp.restore(root/"checkpoints"/key,job.identity())
    assert state["steps"]==12000 and source=="resume.pt" and state["status"]=="finished"
    learner=ARLearner(job)
    learner.restore(state["learner"],12000)
    actor=learner.actor.eval()
    digest=read(DOC/"evidence.json")[arm]["actor"]
    assert weight_hash(actor)==digest
    with np.load(CACHE/f"{arm}-latched.npz") as f:
        strict=dict(f)
    with np.load(CACHE/f"{arm}-margin.npz") as f:
        early=dict(f)
    envs=[[PublicEnv(split="dev") for i in range(50)] for mode in range(2)]
    frames=[[e.reset(seed=i+23000) for i,e in enumerate(group)] for group in envs]
    ctrl=[[Reflect(mode) for i in range(50)] for mode in ("latched","margin")]
    total=np.zeros(50)
    done=np.zeros(50,dtype=int)
    pos=np.zeros_like(strict["pos"])
    for t in range(600):
        raw=actor.act(pack(frames[0],"cuda"))[0].cpu().numpy()
        assert np.isfinite(raw).all()
        for i,u in enumerate(raw):
            for k in (0,1):
                if k and done[i]:
                    continue
                action=ctrl[k][i](frames[k][i].own[:2],u)
                e=envs[k][i]
                frames[k][i],reward,term,trunc=e.step(action)
                if k==0:
                    assert np.array_equal(action,strict["actions"][i,t])
                    assert np.array_equal(e._plant.pos,strict["pos"][i,t+1])
                    assert (term or trunc)==(t==599)
                else:
                    total[i]+=reward
                    pos[i,t+1]=e._plant.pos
                    if term or trunc:
                        done[i]=t+1
    assert done.min()>0 and weight_hash(actor)==digest and np.isfinite(pos).all()
    rows=[]
    for i,e in enumerate(envs[1]):
        r=finish(e._plant,total[i])
        seed=23000+i
        old=ref[arm,seed]
        assert np.array_equal(e._plant._targets,strict["nodes"][i])
        assert np.array_equal(e._plant._required_s,strict["left"][i,0])
        assert abs(float(old["strict_m"])-envs[0][i]._plant.poll.distance_m)<1e-6
        row=dict(arm=arm,seed=seed,steps=done[i],reason=r["reason"],win=int(r["success"]),
                 full=int(r["full"]),replay_m=r["distance_m"],replay_done=r["collected_nodes"],
                 replay_pct=r["coverage"]*100)
        for name,data in (("strict",strict),("early",early)):
            row[name+"_m"]=float(old[name+"_m"])
            row[name+"_done"]=int((data["left"][i,-1]<=1e-8).sum())
            assert np.array_equal(data["nodes"][i],e._plant._targets)
            row[name+"_pct"]=float(old[name+"_pct"])
        rows.append(row)
    return rows


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],int(r["seed"])):r for r in csv.DictReader(f)}
    with (PREV.parent/"E91_margin/pairs.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["mode"]!="none":
                ref[r["arm"],int(r["seed"])]["strict_pct" if r["mode"]=="latched" else "early_pct"]=r["coverage"]
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            sub=compare(arm,ref)
            print(arm,{k:round(float(np.mean([r[k] for r in sub])),4) for k in list(sub[0])[4:]},
                  set(r["reason"] for r in sub),sum(r["early_m"]>r["replay_m"] for r in sub),flush=True)
            rows.extend(sub)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
