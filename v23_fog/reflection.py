"""E47. Assisted inference only. Controller has no simulator or node references."""
from .ar_live import torch, queue
from .audit_e37 import ARMS, BASE, ARLearner, cp, make_job, weight_hash, read, DOC, csv, np
from .job import finish, pack, PublicEnv
from .clip_audit import approach

OUT=DOC.parent/"E47_reflection"
MODES=("none","instant","latched")


class Reflect:
    def __init__(self,mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode=mode
        self.reset()

    def reset(self):
        self.sign=np.ones(2)
        self.events=0

    def __call__(self,xy,action):
        if xy.shape!=(2,) or action.shape!=(2,) or not np.isfinite([xy,action]).all():
            raise ValueError("invalid public frame")
        a=self.sign*action
        if self.mode!="none":
            flip=((xy==0)&(a<0))|((xy==4000)&(a>0))
            if flip.any():
                self.events+=1
                a[flip]*=-1
                if self.mode=="latched":
                    self.sign[flip]*=-1
        return a


@torch.no_grad()
def run(arm,mode,*,sigma=0,capture=None,constant=None):
    if constant is not None and sigma:
        raise ValueError("incompatible controls")
    if sigma not in (0,2,5) or bool(sigma)!=(capture is not None):
        raise ValueError("unregistered replay")
    job=make_job(arm)
    key=f"D04-{arm}-42"
    root=BASE/arm
    dev,=read(root/"logs"/key/"dev.json")
    state,source=cp.restore(root/"checkpoints"/key,job.identity())
    assert state["steps"]==dev["steps"]==12000 and source=="resume.pt"
    learner=ARLearner(job)
    learner.restore(state["learner"],12000)
    model=learner.actor.eval()
    assert weight_hash(model)==dev["actor_sha256"]
    envs=[PublicEnv(split="dev",sigma=sigma) for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    controllers=[Reflect(mode) for _ in envs]
    pos=np.zeros((50,601,2))
    left=np.zeros((50,601,20))
    nodes=np.stack([e._plant._targets for e in envs])
    left[:,0]=[e._plant._required_s for e in envs]
    rewards=np.zeros(50)
    steps=np.zeros(50,dtype=int)
    actions=np.zeros((50,600,2))
    active=list(range(50))
    for t in range(600):
        if not active:
            break
        inputs=[frames[i] if constant is None else constant(i,t,frames[i]) for i in active]
        raw=model.act(pack(inputs,"cuda"))[0].cpu().numpy()
        following=[]
        for i,a in zip(active,raw,strict=True):
            u=controllers[i](frames[i].own[:2],a)
            actions[i,t]=u
            frames[i],reward,term,trunc=envs[i].step(u)
            r=envs[i]._plant
            pos[i,t+1]=r.pos
            left[i,t+1]=np.where(r.discovered,r.left_s,r._required_s)
            if capture is not None:
                capture(i,t+1,tuple(tuple(h) for h in r.radio.history))
            rewards[i]+=reward
            steps[i]+=1
            if not (term or trunc):
                following.append(i)
        active=following
    assert not active and all(np.isfinite(x).all() for x in (pos,left,actions,rewards))
    rows=[]
    for i,e in enumerate(envs):
        r=finish(e._plant,rewards[i])
        orig=dev["rows"][i]
        n=int(steps[i])
        p=pos[i,:n+1]
        assert r["map_seed"]==orig["map_seed"]==23000+i and r["map_hashes"]==orig["map_hashes"]
        if mode=="none" and not sigma and constant is None:
            assert np.array_equal(p,orig["path_m"]) and r["r_train"]==orig["r_train"]
        assert np.isclose(1-left[i,n].sum()/left[i,0].sum(),r["service_fraction"],atol=1e-7,rtol=0)
        dist,seconds=approach(p,nodes[i],left[i,:n+1])
        edge=np.minimum(p[1:],4000-p[1:]).min(1)
        tail=p[-121:]
        span=np.linalg.norm(np.ptp(tail,axis=0))
        arc=np.linalg.norm(np.diff(tail,axis=0),axis=1).sum()
        rows.append(dict(seed=i+23000,arm=arm,mode=mode,steps=n,reason=r["reason"],
                         win=int(r["success"]),full=int(r["full"]),collected=r["collected_nodes"],
                         found=r["found_nodes"],service=100*r["service_fraction"],coverage=100*r["coverage"],
                         energy=r["total_energy_j"]/1000,edge=100*(edge<=5).mean(),
                         stall=int(span<=5) if n>=120 else "",
                         loop=int(span<=250 and arc>=max(300,3*span)) if n>=120 else "",
                         flips=controllers[i].events,meters=dist,seconds=seconds))
    assert weight_hash(model)==dev["actor_sha256"]
    dest=BASE.parent/"E50"/str(sigma) if sigma else BASE.parent/"E47"
    if constant is not None:
        dest=BASE.parent/"E51"
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/f"{arm}-{mode}.npz",pos=pos,left=left,nodes=nodes,steps=steps,actions=actions)
    return rows


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            for mode in MODES:
                rr=run(arm,mode)
                rows.extend(rr)
                if mode=="none":
                    control=rr
                diff=np.array([r["collected"]-c["collected"] for r,c in zip(rr,control)])
                print(arm,mode,[int((diff*k>0).sum()) for k in (1,-1)],
                      {k:round(float(np.mean([r[k] for r in rr if r[k]!=""])),5)
                       for k in ("win","full","collected","found","coverage","energy","edge","stall","loop","service")},
                      set(r["reason"] for r in rr),flush=True)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()

