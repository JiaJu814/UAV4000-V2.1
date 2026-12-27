"""Recover all physical contact intervals and completed polling windows."""
from uav_cont.geometry import trajectory
from v22_fog.polling import PollingState, in_lens
from .misses86 import BASE, CACHE, OUT as PREV, csv, np, read
from .missed import closest

OUT=PREV.parent/"E87_windows"


def contact(x,y,node):
    d=y-x
    offset=x-node
    a=d@d
    b=d@offset
    c=offset@offset-600**2
    if a<1e-18:
        return (0.,1.) if c<=0 else None
    disc=b*b-a*c
    if disc<0:
        return None
    root=np.sqrt(disc)
    lo=max(0.,(-b-root)/a)
    hi=min(1.,(-b+root)/a)
    return (lo,hi) if hi>=lo else None


def check(r):
    arm,sigma=r["arm"],int(r["sigma"])
    i,j=int(r["seed"])-23000,int(r["node"])-1
    with np.load(BASE/arm/"replay83.npz") as f:
        nodes=f["nodes"][i]
    node=nodes[j]
    src=CACHE/arm/f"sigma{sigma}"
    with np.load(src.with_suffix(".npz")) as f:
        p,a,l=f["pos"][i],f["actions"][i],f["left"][i]
    assert np.isfinite(p).all() and np.isfinite(a).all() and (l[:,j]==l[0,j]).all()
    poll=PollingState()
    v=np.zeros(2)
    seen=np.zeros(20,dtype=bool)
    intervals=[]
    queries=[]
    paths=[p[:1]]
    for t,u in enumerate(a):
        times,path,v,_=trajectory(p[t],v,u,2.5,20.,2.)
        assert np.array_equal(p[t+1],path[-1])
        paths.append(path[1:])
        for k,dt in enumerate(np.diff(times)):
            pair=contact(path[k],path[k+1],node)
            if pair is not None:
                intervals.append(t*2.5+times[k]+dt*np.array(pair))
        w=poll.advance(times,path)
        if w is not None and w.q_end is not None:
            seen|=in_lens(nodes,w.q_start,w.q_end,600.)
            queries.append((t*2.5+w.end_s,np.linalg.norm(w.q_start-node),np.linalg.norm(w.q_end-node)))
    assert abs(closest(np.vstack(paths),node[None])[0]-float(r["distance"]))<1e-7
    assert not seen[j] and seen.sum()==read(src.with_suffix(".json"))["rows"][i]["found"]
    q=np.array(queries)
    assert np.isfinite(q).all() and (np.diff(q[:,0])>0).all() and (q[:,1:].max(1)>600).all()
    start,end=intervals[0][0],intervals[-1][1]
    one=int((q[:,1:].min(1)<=600).sum())
    best=q[q[:,1:].max(1).argmin()]
    return dict(arm=arm,sigma=sigma,seed=i+23000,node=j+1,first=start,last=end,
                inside=sum(b-a for a,b in intervals),last_poll=q[-1,0],after=int(start>q[-1,0]),
                one=one,best_end=best[0],start_m=best[1],end_m=best[2],remainder_m=100-poll.distance_m%100)


if __name__=="__main__":
    with (PREV/"changes.csv").open(encoding="utf-8-sig") as f:
        rows=[check(r) for r in csv.DictReader(f) if r["after"]=="0" and float(r["distance"])<=600]
    assert len(rows)==7
    for r in rows:
        print(r["arm"],[round(float(v),3) for v in list(r.values())[1:]])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
