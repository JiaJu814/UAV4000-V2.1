"""Closed-loop frozen residual evaluation. Only public inputs to both models."""
from .center69 import centered, BASE, DOC, read, weight_hash, csv, np, models, INIT
from .job import pack, PublicEnv, finish
from .ar_live import torch, queue
from .clip_audit import approach

OUT=DOC.parent/"E70_closed"
ROOT=BASE/"persistent"


def stats(r,p,left,nodes):
    assert abs(1-left[-1].sum()/left[0].sum()-r["service_fraction"])<1e-7
    assert np.diff(left,axis=0).max()<=1e-8 and left.min()>=-1e-8
    dist,seconds=approach(p,nodes,left)
    x,y=p[1:].T
    tail=p[-121:]
    span=np.linalg.norm(np.ptp(tail,axis=0))
    arc=np.linalg.norm(np.diff(tail,axis=0),axis=1).sum()
    return dict(win=int(r["success"]),full=int(r["full"]),found=r["found_nodes"],
                collected=r["collected_nodes"],service=100*r["service_fraction"],
                coverage=100*r["coverage"],kJ=r["total_energy_j"]/1000,
                edge=100*(np.minimum(p[1:],4000-p[1:]).min(1)<=5).mean(),
                west=100*(x<=5).mean(),east=100*(x>=3995).mean(),
                south=100*(y<=5).mean(),north=100*(y>=3995).mean(),
                stall=int(span<=5),loop=int(span<=250 and arc>=max(300,3*span)),
                meters=dist,seconds=seconds)


@torch.no_grad()
def run():
    initial,model,h=models("persistent")
    dev,=read(ROOT/"logs/D04-persistent-42/dev.json")
    with np.load(ROOT/"replay65.npz") as data:
        ref,need,nodes=data["pos"],data["left"],data["nodes"]
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    pos=np.zeros_like(ref)
    left=np.zeros_like(need)
    left[:,0]=need[:,0]
    actions=np.zeros((50,600,2))
    steps=np.zeros(50,dtype=int)
    reward=np.zeros(50)
    active=list(range(50))
    for i,e in enumerate(envs):
        assert np.array_equal(nodes[i],e._plant._targets) and np.array_equal(left[i,0],e._plant._required_s)
        assert np.array_equal(ref[i],dev["rows"][i]["path_m"])
    for t in range(600):
        if not active:
            break
        a=centered(pack([frames[i] for i in active],"cuda"),initial,model).cpu().numpy()
        assert np.isfinite(a).all()
        following=[]
        for i,u in zip(active,a,strict=True):
            actions[i,t]=u
            frames[i],r,term,trunc=envs[i].step(u)
            reward[i]+=r
            steps[i]+=1
            p=envs[i]._plant
            pos[i,t+1]=p.pos
            left[i,t+1]=np.where(p.discovered,p.left_s,p._required_s)
            if not (term or trunc):
                following.append(i)
        active=following
    assert not active and all(np.isfinite(v).all() for v in (pos,left,reward))
    assert weight_hash(initial)==INIT and weight_hash(model)==h
    rows=[]
    for i,e in enumerate(envs):
        orig=dev["rows"][i]
        r=finish(e._plant,reward[i])
        assert orig["map_hashes"]==r["map_hashes"] and orig["map_seed"]==r["map_seed"]==23000+i
        n=steps[i]
        x=stats(orig,ref[i],need[i],nodes[i])
        y=stats(r,pos[i,:n+1],left[i,:n+1],nodes[i])
        rows.append(dict(seed=23000+i,arm="persistent",steps=n,reason=r["reason"],
                         **{"ref_"+k:v for k,v in x.items()},**y))
    for k in y:
        diff=[r[k]-r["ref_"+k] for r in rows]
        print(k,*[round(float(np.mean([r[p+k] for r in rows])),6) for p in ("ref_","")],
              sum(v>0 for v in diff),sum(v<0 for v in diff))
    print(set(r["reason"] for r in rows),[sum(r[p+"meters"] for r in rows)/sum(r[p+"seconds"] for r in rows)
                                         for p in ("ref_","")])
    np.savez_compressed(ROOT/"closed70.npz",pos=pos,left=left,nodes=nodes,steps=steps,actions=actions)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with queue.exclusive():
        run()
