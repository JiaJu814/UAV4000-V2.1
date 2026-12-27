"""Separate north-wall sliding from productive movement."""
from .audit_e57 import ARMS, BASE, DOC, csv, np, read, stats

OUT=DOC.parent/"E59_slide"


def measure(p,left):
    x,y=p[-121:].T
    north=p[:,1]>=3995
    back=np.maximum.accumulate(north)&(p[:,1]<=3900)
    delta=left[-121]-left[-1]
    return dict(north_pct=100*(y[1:]>=3995).mean(),distance=np.abs(np.diff(x)).sum(),
                net=abs(x[-1]-x[0]),slide=int((y>=3995).all() and abs(x[-1]-x[0])>5),
                exit100=int(back.any()),added=int(((left[-121]>1e-8)&(left[-1]<=1e-8)).sum()),
                service_pp=100*delta.sum()/left[0].sum())


def load(arm,exp,file):
    root=BASE.parent/exp/arm
    records=read(root/"logs"/f"D04-{arm}-42"/"dev.json")[0]["rows"]
    with np.load(root/file) as d:
        p,l,n=d["pos"],d["left"],d["nodes"]
    assert np.isfinite(p).all() and np.isfinite(l).all() and np.isfinite(n).all()
    assert len(records)==len(p)==len(l)==50
    for i,r in enumerate(records):
        assert r["map_seed"]==23000+i and np.array_equal(p[i],r["path_m"])
        assert abs(1-l[i,-1].sum()/l[i,0].sum()-r["service_fraction"])<1e-7
    return records,p,l,n


def main():
    rows=[]
    for arm in ARMS:
        a,p,l,n=load(arm,"E37","replay40.npz")
        b,q,m,o=load(arm,"E57","replay57.npz")
        assert np.array_equal(n,o) and np.array_equal(l[:,0],m[:,0])
        for i,(u,v) in enumerate(zip(a,b,strict=True)):
            assert u["map_hashes"]==v["map_hashes"]
            old,new=stats(u)["stall"],stats(v)["stall"]
            ref=measure(p[i],l[i])
            rows.append(dict(seed=23000+i,arm=arm,old=old,new=new,released=int(old and not new),
                             **{"ref_"+k:x for k,x in ref.items()},**measure(q[i],m[i])))
        for subset in (rows[-50:],[r for r in rows[-50:] if r["released"]]):
            if not subset:continue
            for prefix in ("ref_",""):
                print(arm,len(subset),prefix,[round(float(sum(r[prefix+k] for r in subset)),4) for k in ref])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
