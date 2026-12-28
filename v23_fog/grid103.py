"""Conservative full-cell discovery certificate on a fixed map-independent path."""
from .stop102 import OUT as SRC, trajectory, np, csv
from .home97 import CACHE
from .windows87 import PollingState

OUT=SRC.parent/"E103_grid"


def windows():
    with np.load(CACHE.parent/"E102/sweep.npz") as f:
        a,p=f["actions"],f["pos"]
    poll=PollingState()
    v=np.zeros(2)
    for i,u in enumerate(a[:556]):
        t,path,v,hit=trajectory(p[i],v,u)
        assert not hit and np.array_equal(p[i+1],path[-1])
        w=poll.advance(t,path)
        if w is not None and w.q_end is not None:
            yield w.q_start,w.q_end,i*2.5+w.end_s


if __name__=="__main__":
    x=np.arange(5,4000,10.)
    best=np.full((400,400),np.inf)
    last=0.
    for count,(a,b,t) in enumerate(windows(),1):
        assert last<t<=1390 and np.isfinite([a,b]).all()
        last=t
        def squared(z):
            return (x[None,:]-z[0])**2+(x[:,None]-z[1])**2
        np.minimum(best,np.maximum(squared(a),squared(b)),out=best)
    best=np.sqrt(best)
    assert np.isfinite(best).all()
    margin=600-np.sqrt(50)-best
    print(count,last,(best<=600).sum(),(margin>=0).sum(),best.max(),margin.min(),np.unravel_index(best.argmax(),best.shape))
    rows=[dict(y_m=y,centers=(d<=600).sum(),certified=(m>=0).sum(),worst_m=d.max(),margin_m=m.min())
          for y,d,m in zip(x,best,margin,strict=True)]
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
