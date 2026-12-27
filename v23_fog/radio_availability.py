"""Four-reply availability on fixed trajectories. No estimator feeds the policy."""
from .audit_e37 import ARMS, BASE, DOC, csv, np
from .public import PublicEnv
from .multistart import search

OUT=DOC.parent/"E42_radio"


def locate(history):
    xy=np.array([(r.uav_x,r.uav_y) for r in history])
    rx=np.array([r.dbm for r in history])
    assert len(history)==4 and np.isfinite(xy).all() and np.isfinite(rx).all()
    # Distinguish an empty coarse lattice from other estimator failures.
    lo=np.maximum(0.,(xy-600).max(0))
    hi=np.minimum(4000.,(xy+600).min(0))
    grid=np.stack(np.meshgrid(*[np.arange(l,h+1e-9,20.) for l,h in zip(lo,hi)]),axis=-1).reshape(-1,2)
    if not (np.square(grid[:,None,:]-xy).sum(2)<=600**2+1e-8).all(1).any():
        return None
    return search(xy,rx)[0]["four02"][0]


def replay(arm,i,c,sigma=0):
    env=PublicEnv(split="dev",sigma=sigma)
    env.reset(seed=23000+i)
    e=env._plant
    assert np.array_equal(e._targets,c["nodes"][i])
    assert np.array_equal(e._required_s,c["left"][i,0])
    out=[dict(seed=23000+i,arm=arm,node=j+1,sigma=sigma,replies=0,step=0,
              pending="",error="",close="") for j in range(20)]
    for t,u in enumerate(c["actions"][i],1):
        _,_,term,trunc=env.step(u)
        left=np.where(e.discovered,e.left_s,e._required_s)
        if not (np.array_equal(e.pos,c["pos"][i,t]) and np.array_equal(left,c["left"][i,t])
                and (term or trunc)==(t==600)):
            raise ValueError((arm,i,t))
        for j,h in enumerate(e.radio.history):
            r=out[j]
            r["replies"]=len(h)
            if len(h)==4 and not r["step"]:
                est=locate(h)
                r.update(step=t,pending=int(left[j]>1e-8))
                if est is not None:
                    error=np.linalg.norm(est-e._targets[j])
                    r.update(error=error,close=int(error<=100))
    return out


def summarize(rows):
    for a in ARMS:
        group=[r for r in rows if r["arm"]==a]
        valid=[r for r in group if r["error"]!=""]
        print(a,len(group),sum(not r["replies"] for r in group),sum(bool(r["step"]) for r in group),
              sum(r["pending"]==1 for r in group),len(valid),sum(r["close"] for r in valid),
              np.percentile([r["error"] for r in valid],[50,95]),
              sum(r["close"] and r["pending"] for r in valid))


def run(out,sigmas):
    rows=[]
    for sigma in sigmas:
        group=[]
        for arm in ARMS:
            with np.load(BASE/arm/"replay40.npz") as f:
                c=dict(f)
            for i in range(50):
                group.extend(replay(arm,i,c,sigma))
        summarize(group)
        rows.extend(group)
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run(OUT,[0])

