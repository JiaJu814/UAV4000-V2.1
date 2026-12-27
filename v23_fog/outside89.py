"""Upper bound on coverage for a fixed physical polyline and grid-center sampling."""
from v22_fog.polling import lens_mask
from .windows87 import PollingState, trajectory
from .slide59 import ARMS, DOC, csv, np, load

OUT=DOC.parent/"E89_outside"
R=600+np.sqrt(50.)
HALF=(8000000-np.pi*R**2)/(2*R)


CENTERS=np.arange(-595.,4600.,10.)
assert len(CENTERS)==520


def update_coverage(mask,start,end,radius):
    x0,y0=np.searchsorted(CENTERS,np.maximum(start,end)-radius)
    x1,y1=np.searchsorted(CENTERS,np.minimum(start,end)+radius,side="right")
    mask[y0:y1,x0:x1]|=lens_mask(CENTERS[None,x0:x1],CENTERS[y0:y1,None],start,end,radius)


def audit(r,p,a):
    mask=np.zeros((520,520),dtype=bool)
    v=np.zeros(2)
    poll=PollingState()
    seconds=0.
    count=0
    for t,u in enumerate(a):
        times,path,v,_=trajectory(p[t],v,u,2.5,20.,2.)
        assert np.array_equal(path[-1],p[t+1])
        w=poll.advance(times,path)
        if w is not None:
            seconds+=w.duration
            if w.q_end is not None:
                count+=1
                update_coverage(mask,w.q_start,w.q_end,600.)
    length=poll.distance_m
    assert abs(length-r["distance_m"])<1e-6 and abs(seconds-r["query_s"])<1e-7
    assert abs(count*.5+(.5-poll.query_rem_s if poll.query_rem_s else 0)-seconds)<1e-7
    inside=mask[60:-60,60:-60].sum()
    assert inside==r["covered_cells"]
    outside=mask.sum()-inside
    bound=(np.pi*R**2+2*R*length)/160000-outside/1600
    actual=inside/1600
    assert actual<=bound and abs(actual-r["coverage"]*100)<1e-7
    return dict(length_m=length,queries=count,upper_pct=bound,actual_pct=actual,
                gap_pp=bound-actual,below=int(bound<50),outside_pp=outside/1600,outside_fraction_pct=100*outside/mask.sum())


def main():
    from .slide59 import BASE
    rows=[]
    print("Uncorrected minimum",HALF)
    for arm in ARMS:
        for exp in ("E73","E83"):
            file="replay"+exp[1:]+".npz"
            rec,p,_,_=load(arm,exp,file)
            with np.load(BASE.parent/exp/arm/file) as f:
                a=f["actions"]
            assert np.isfinite(a).all() and a.shape==(50,600,2)
            for i,r in enumerate(rec):
                rows.append(dict(arm=arm,exp=exp,seed=23000+i,**audit(r,p[i],a[i])))
            print(arm,exp,[(k,round(float(np.mean([r[k] for r in rows[-50:]])),4))
                           for k in list(rows[0])[3:]],np.percentile([r["upper_pct"] for r in rows[-50:]],[0,100]))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
