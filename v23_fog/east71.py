"""Phase-aligned service decomposition on E65 and E70 paths."""
from .closed70 import ROOT, DOC, OUT as SOURCE, np, csv

OUT=DOC.parent/"E71_east"


def load(file):
    with np.load(ROOT/file) as data:
        p,l,n,a=[data[k] for k in ("pos","left","nodes","actions")]
    assert p.shape==(50,601,2) and l.shape==(50,601,20) and n.shape==(50,20,2) and a.shape==(50,600,2)
    assert all(np.isfinite(x).all() for x in (p,l,n,a))
    assert np.diff(l,axis=1).max()<=1e-8 and l.min()>=-1e-8
    return p,l,n,a


def measure(p,l,a,common):
    m=p[:-1,0]>=3995
    t=int(m.argmax()) if m.any() else 600
    back=bool(m.any() and (p[t:,0]<=3900).any())
    east=int((a[m,0]>0).sum())
    r=dict(entry=t,near=int(m.sum()),east=east,retreat=int(back),
           locked=int(not back and 2*east>m.sum()),net=abs(p[-1,1]-p[t,1]))
    for name,s in (("own",t),("shared",common)):
        for label,i,j in (("before",0,s),("after",s,600)):
            r[name+"_"+label]=int(((l[i]>1e-8)&(l[j]<=1e-8)).sum())
            r[name+"_"+label+"_pp"]=100*(l[i]-l[j]).sum()/l[0].sum()
    return r


def main():
    x,y=load("replay65.npz"),load("closed70.npz")
    assert np.array_equal(x[2],y[2]) and np.array_equal(x[1][:,0],y[1][:,0])
    with (SOURCE/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref=list(csv.DictReader(f))
    assert len(ref)==50
    rows=[]
    for i,r in enumerate(ref):
        assert int(r["seed"])==23000+i and int(r["steps"])==600
        common=min(next(iter(np.flatnonzero(v[0][i,:-1,0]>=3995)),600) for v in (x,y))
        for name,prefix,(p,l,n,a) in (("E65","ref_",x),("E70","",y)):
            d=measure(p[i],l[i],a[i],common)
            for split in ("own","shared"):
                assert d[split+"_before"]+d[split+"_after"]==int(r[prefix+"collected"])
                assert abs(d[split+"_before_pp"]+d[split+"_after_pp"]-float(r[prefix+"service"]))<1e-5
            rows.append(dict(seed=i+23000,arm=name,common=common,**d))
    for name in ("E65","E70"):
        sub=[r for r in rows if r["arm"]==name]
        print(name,sum(r["entry"]==600 for r in sub),{k:round(float(np.mean([r[k] for r in sub])),5)
                                                    for k in list(sub[0])[2:]})
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
