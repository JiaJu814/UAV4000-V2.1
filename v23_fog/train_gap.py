"""E55. Compare recorded episodes with frozen deterministic and sampled policy."""
from .reflection import BASE, ARMS, DOC, make_job, cp, ARLearner, PublicEnv, weight_hash
from .reflection import read, np, csv, queue, torch, pack, finish
from .context import Context
from .clip_audit import approach

OUT=DOC.parent/"E55_train_gap"


def summarize(r,arm,mode):
    assert r["steps"]==600 and not r["success"] and r["reason"]=="timeout"
    return dict(seed=r["map_seed"],arm=arm,mode=mode,collected=r["collected_nodes"],
                found=r["found_nodes"],coverage=r["coverage"]*100,service=r["service_fraction"]*100,
                hover=r["hover_s"],energy=r["total_energy_j"]/1000,win=int(r["success"]),
                full=int(r["full"]),reason=r["reason"],edge="",touch="",meters="",seconds="")


@torch.no_grad()
def replay(model,records,arm,mode):
    envs=[PublicEnv(split="train") for r in records]
    frames=[e.reset(seed=r["map_seed"]) for e,r in zip(envs,records)]
    ctx=Context(ARMS[arm],42,"cuda")
    rng=ctx.rng.get_state()
    global_rng=torch.cuda.get_rng_state()
    pos=np.zeros((16,601,2))
    left=np.empty((16,601,20))
    nodes=np.stack([e._plant._targets for e in envs])
    left[:,0]=[e._plant._required_s for e in envs]
    actions=np.empty((16,600,2))
    reward=np.zeros(16)
    for t in range(600):
        x=pack(frames,"cuda")
        reset=torch.full((16,),t==0,dtype=torch.bool,device="cuda")
        a=model.act(x)[0] if mode=="mean" else ctx.sample(model,x,reset)[0]
        actions[:,t]=a.cpu().numpy()
        for i,e in enumerate(envs):
            frames[i],r,term,trunc=e.step(actions[i,t])
            assert (term or trunc)==(t==599)
            reward[i]+=r
            p=e._plant
            pos[i,t+1]=p.pos
            left[i,t+1]=np.where(p.discovered,p.left_s,p._required_s)
    assert torch.equal(global_rng,torch.cuda.get_rng_state())
    assert torch.equal(rng,ctx.rng.get_state())==(mode=="mean")
    assert all(np.isfinite(x).all() for x in (pos,left,reward,actions))
    rows=[]
    for i,e in enumerate(envs):
        r=finish(e._plant,reward[i])
        assert r["map_hashes"]==records[i]["map_hashes"]
        row=summarize(r,arm,mode)
        d=np.minimum(pos[i,1:],4000-pos[i,1:]).min(axis=1)
        dist,seconds=approach(pos[i],nodes[i],left[i])
        row.update(edge=100*(d<=5).mean(),touch=int((d==0).sum()),meters=dist,seconds=seconds)
        rows.append(row)
    dest=BASE.parent/"E55"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f"{arm}-{mode}.npz",nodes=nodes,actions=actions,pos=pos,left=left)
    return rows


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    with queue.exclusive():
        ids=None
        for arm in ARMS:
            job=make_job(arm)
            key=f"D04-{arm}-42"
            root=BASE/arm
            dev,=read(root/"logs"/key/"dev.json")
            state,src=cp.restore(root/"checkpoints"/key,job.identity())
            assert src=="resume.pt" and state["steps"]==12000
            records=state["episodes"]
            assert [r["lane"] for r in records]==list(range(16))
            maps=[(r["map_seed"],r["map_hashes"]) for r in records]
            assert ids is None or maps==ids
            ids=maps
            learner=ARLearner(job)
            learner.restore(state["learner"],12000)
            model=learner.actor.eval()
            assert weight_hash(model)==dev["actor_sha256"]
            for mode in ("recorded","mean","sample"):
                rr=([summarize(r,arm,mode) for r in records] if mode=="recorded"
                    else replay(model,records,arm,mode))
                assert weight_hash(model)==dev["actor_sha256"]
                rows.extend(rr)
                print(arm,mode,{k:round(float(np.mean([r[k] for r in rr])),4)
                      for k in ("collected","found","coverage","service","hover","energy","edge","touch")
                      if rr[0][k]!=""},flush=True)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
