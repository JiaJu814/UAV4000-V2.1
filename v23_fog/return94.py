"""Bound how far inertia can carry a reflected command toward the launch corner."""
from uav_cont.config import DT_S, V_MAX_MS, A_MAX_MS2, BASE_LAND_RADIUS_M
from .windows87 import trajectory
from .prefix92 import CACHE, OUT as PREV, ARMS, csv, np

OUT=PREV.parent/"E94_return"
V=V_MAX_MS
DT=DT_S
ALPHA=min(1.,A_MAX_MS2*DT/(2*V))
LOWER=600.-DT*V-DT*V/ALPHA


def check(p,a):
    assert np.isfinite(p).all() and np.isfinite(a).all()
    assert not ((p[:-1].astype(np.float32)<=600)&(a<0)).any()
    v=np.zeros(2)
    for t,u in enumerate(a):
        _,path,nv,_=trajectory(p[t],v,u)
        assert np.array_equal(p[t+1],path[-1]) and np.linalg.norm(nv)<=V+1e-9
        verify_step(p[t],v,path,nv)
        v=nv
    crossed=np.flatnonzero((p>600).any(1))
    assert len(crossed)>0
    t=int(crossed[0])
    axis=int(np.argmax(p[t]))
    low=p[t:,axis].min()
    assert low>=LOWER-1e-7
    return dict(first=t,axis=axis,lowest=low,min_radius=np.linalg.norm(p[t:],axis=1).min(),
                after_entry=int((p[t:,axis]<=600).any()),final_radius=np.linalg.norm(p[-1]))


def verify_step(x,v,path,nv):
    inside=x<=600
    neg=np.maximum(-v,0.)
    assert (np.maximum(-nv,0.)[inside]<=(1-ALPHA)*neg[inside]+1e-9).all()
    assert (path[:,inside]>=x[inside]-DT*neg[inside]-1e-9).all()


def stress():
    lows=[]
    for sign in (-1,1):
        for angle in np.linspace(-np.pi/2,np.pi/2,101):
            x=np.array([600.001,2000.])
            v=V*np.array([-np.cos(angle),np.sin(angle)])
            for t in range(60):
                a=[-1.,0.] if t==0 else [0.,sign*(-1.)**t]
                a=np.asarray(a)
                flip=((x<=600)&(a<0))|((x>=3400)&(a>0))
                a[flip]*=-1
                _,path,nv,_=trajectory(x,v,a)
                verify_step(x,v,path,nv)
                lows.append(path[:,0].min())
                x,v=path[-1],nv
    assert min(lows)>=LOWER
    return min(lows)


if __name__=="__main__":
    assert (V,DT,A_MAX_MS2,BASE_LAND_RADIUS_M)==(20.,2.5,2.,20.)
    assert LOWER>BASE_LAND_RADIUS_M
    print(ALPHA,LOWER,stress())
    rows=[]
    for arm in ARMS:
        with np.load(CACHE/f"{arm}-margin.npz") as f:
            assert (f["steps"]==600).all()
            for i,(p,a) in enumerate(zip(f["pos"],f["actions"],strict=True)):
                rows.append(dict(arm=arm,seed=23000+i,**check(p,a)))
        sub=rows[-50:]
        print(arm,len(sub),min(r["lowest"] for r in sub),min(r["min_radius"] for r in sub),
              sum(r["after_entry"] for r in sub),np.mean([r["final_radius"] for r in sub]),
              min(r["first"] for r in sub),max(r["first"] for r in sub))
    assert len(rows)==100
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
