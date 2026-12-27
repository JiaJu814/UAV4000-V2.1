"""Replay fixed decisions and compare service proxy with actual public history."""
from .slide59 import ARMS, BASE, DOC, csv, np, load
from .public import PublicEnv

OUT=DOC.parent/"E61_public_contact"


def replay(seed,p,left,a):
    env=PublicEnv(split="dev")
    obs=env.reset(seed=seed)
    ages=np.full((600,20),-1.,dtype=np.float32)
    for t,u in enumerate(a):
        plant=env._plant
        assert np.array_equal(plant.pos,p[t])
        assert np.array_equal(np.where(plant.discovered,plant.left_s,plant._required_s),left[t])
        valid=obs.radio[:,0,4]>0
        need,ack=obs.service.T
        assert np.array_equal(valid,need>0)
        assert np.isfinite(obs.radio).all() and np.isfinite(obs.service).all()
        assert np.allclose((need-ack)[valid],left[t,valid],atol=1e-5,rtol=0)
        active=valid&(need>ack)
        ages[t,active]=obs.radio[active,0,3]
        assert (ages[t,active]>=0).all()
        obs,_,term,trunc=env.step(u)
        assert (term or trunc)==(t==599)
    assert np.array_equal(plant.pos,p[-1])
    assert np.array_equal(np.where(plant.discovered,plant.left_s,plant._required_s),left[-1])
    return ages


def measure(p,left,a,ages):
    proxy=((left[:-1]>1e-8)&(left[0]-left[:-1]>1e-8)).any(1)
    public=(ages>=0).any(1)
    for name,m in (("near",p[:-1,1]>=3995),("away",p[:-1,1]<3995)):
        age=ages[m]
        valid=age[age>=0]
        yield dict(zone=name,n=int(m.sum()),both=int((m&proxy&public).sum()),
                   public_only=int((m&~proxy&public).sum()),proxy_only=int((m&proxy&~public).sum()),
                   neither=int((m&~proxy&~public).sum()),up=int((m&public&(a[:,1]>0)).sum()),
                   readings=len(valid),age_sum_s=valid.sum(dtype=np.float64))


def main():
    rows=[]
    for arm in ARMS:
        for exp,file in (("E37","replay40.npz"),("E57","replay57.npz")):
            records,p,l,n=load(arm,exp,file)
            root=BASE.parent/exp/arm
            with np.load(root/file) as d:
                actions=d["actions"]
            assert np.isfinite(actions).all() and actions.shape==(50,600,2)
            buf=[]
            for i,r in enumerate(records):
                age=replay(r["map_seed"],p[i],l[i],actions[i])
                buf.append(age)
                for m in measure(p[i],l[i],actions[i],age):
                    rows.append(dict(seed=i+23000,arm=arm,exp=exp,**m))
            np.savez_compressed(root/"age61.npz",age=buf)
            for zone in ("near","away"):
                print(arm,exp,zone,[round(float(sum(x[k] for x in rows[-100:] if x["zone"]==zone)),3)
                                    for k in list(m)[1:]],flush=True)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
