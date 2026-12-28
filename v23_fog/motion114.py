"""Read-only first-contact audit of the previously frozen PPO runs."""
from v22_fog.polling import in_lens
from .bearing113 import OUT as PREV, read, np, windows, direction, save, queue
from .windows87 import BASE, CACHE

OUT=PREV.parent/"E114_motion"


def cases():
    refs=read(PREV.parent/"E85_signal")
    assert len(refs)==300
    for arm in ("independent","persistent"):
        with np.load(BASE/arm/"replay83.npz") as f:
            nodes=f["nodes"]
        for sigma in (0,2,5):
            with np.load(CACHE/arm/f"sigma{sigma}.npz") as f:
                pos,left,actions,end=(f[k] for k in ("pos","left","actions","end"))
            group=[r for r in refs if r["arm"]==arm and int(r["sigma"])==sigma]
            assert len(group)==50
            for i,r in enumerate(group):
                assert int(r["seed"])==23000+i and end[i]==int(r["steps"])
                seen=np.zeros(20,bool)
                hits=[]
                for t,prev,w in windows(actions[i,:end[i]]):
                    fresh=in_lens(nodes[i],w.q_start,w.q_end,600.)&~seen
                    seen|=fresh
                    for n in np.flatnonzero(fresh):
                        if t<end[i] and left[i,t,n]>1e-8:
                            hits.append((t,n,prev,w))
                assert seen.sum()==int(r["found"]) and len(hits)==int(r["open1"])
                yield r,nodes[i],pos[i],actions[i],hits


def audit(r,nodes,p,a,hits):
    counts=dict(eligible=0,front=0,now=0,closer=0,farther=0,stationary=0,equal_moving=0)
    for t,n,prev,w in hits:
        d=direction(prev,w)
        if d is None:
            continue
        x=nodes[n]
        counts["eligible"]+=1
        counts["front"]+=int(d@(x-w.q_end)>0)
        counts["now"]+=int(d@(x-p[t])>0)
        diff=np.linalg.norm(x-p[t+1])-np.linalg.norm(x-p[t])
        if np.linalg.norm(p[t+1]-p[t])<=1e-7:
            key="stationary"
        elif abs(diff)<=1e-7:
            key="equal_moving"
        else:
            key="closer" if diff<0 else "farther"
        counts[key]+=1
    return dict(seed=r["seed"],arm=r["arm"],sigma=r["sigma"],pending=len(hits),**counts)


def run(out,func):
    with queue.exclusive():
        rows=[func(*case) for case in cases()]
    for arm in ("independent","persistent"):
        for sigma in ("0","2","5"):
            group=[r for r in rows if r["arm"]==arm and r["sigma"]==sigma]
            print(arm,sigma,[round(sum(r[k] for r in group),4) for k in list(rows[0])[3:]])
    save(rows,out)


if __name__=="__main__":
    run(OUT,audit)
