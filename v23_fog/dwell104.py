"""Lower bound on cumulative service time following certified discovery."""
from v22_fog.polling import subpath,lens_mask
from .grid103 import CACHE, PollingState, trajectory, np, csv, OUT as PREV

OUT=PREV.parent/"E104_dwell"
X=np.arange(5.,4000.,10.)
R=600.-np.sqrt(50.)-1e-7


def events():
    with np.load(CACHE.parent/"E102/sweep.npz") as f:
        a,p=f["actions"],f["pos"]
    poll=PollingState()
    v=np.zeros(2)
    query=rx=count=0
    for i,u in enumerate(a[:556]):
        times,path,v,hit=trajectory(p[i],v,u)
        assert not hit and np.array_equal(p[i+1],path[-1])
        w=poll.advance(times,path)
        spans=[(0.,times[-1])] if w is None else [(0.,w.start_s),(w.end_s,times[-1])]
        if w is not None:
            query+=w.duration
        for index,(lo,hi) in enumerate(spans):
            if index and w.q_end is not None:
                count+=1
                yield "query",w.q_start,w.q_end,i*2.5+w.end_s
            if hi>lo:
                t,part=subpath(times,path,lo,hi)
                for x,y,dt in zip(part[:-1],part[1:],np.diff(t),strict=True):
                    rx+=dt
                    yield "rx",x,y,dt
    assert count==219 and abs(query-109.5)<1e-7 and abs(query+rx-1390)<1e-7


def bound():
    seen=np.zeros((400,400),dtype=bool)
    dwell=np.zeros_like(seen,dtype=float)
    for kind,x,y,dt in events():
        lo,bottom=np.searchsorted(X,np.maximum(x,y)-R)
        hi,top=np.searchsorted(X,np.minimum(x,y)+R,side="right")
        block=np.s_[bottom:top,lo:hi]
        within=lens_mask(X[None,lo:hi],X[bottom:top,None],x,y,R)
        if kind=="query":
            seen[block]|=within
        else:
            dwell[block]+=dt*(within&seen[block])
    assert seen.all() and np.isfinite(dwell).all()
    return dwell


if __name__=="__main__":
    d=bound()
    print(np.percentile(d,[0,1,5,50,95,100]),np.unravel_index(d.argmin(),d.shape))
    print([(s,int((d>=s+1e-7).sum())) for s in (5,10,15,20,25,30,50,100)])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(("y_m","pass5","minimum_s","median_s","worst_x_m"))
        for y,row in zip(X,d,strict=True):
            w.writerow((y,(row>=5+1e-7).sum(),row.min(),np.median(row),X[row.argmin()]))
