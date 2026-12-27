"""Paired geometry of uncollected nodes. No policy inference."""
from .signal85 import BASE, CACHE, ARMS, OUT as PREV, csv, np, read
from .missed import flight, closest

OUT=PREV.parent/"E86_misses"


def main():
    rows=[]
    changes=[]
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],int(r["sigma"]),int(r["seed"])):r for r in csv.DictReader(f)}
    assert len(ref)==300
    for arm in ARMS:
        with np.load(BASE/arm/"replay83.npz") as f:
            nodes,need,base,original=f["nodes"],f["left"],f["pos"],f["actions"]
        for sigma in (0,2,5):
            src=CACHE/arm/f"sigma{sigma}"
            cache=read(src.with_suffix(".json"))
            assert cache["digest"]==read(BASE/arm/"logs"/f"D04-{arm}-42"/"dev.json")[0]["actor_sha256"]
            with np.load(src.with_suffix(".npz")) as f:
                p,l,u=f["pos"],f["left"],f["actions"]
                assert (f["end"]==600).all()
            assert all(np.isfinite(x).all() for x in (nodes,p,l,u))
            assert np.array_equal(need[:,0],l[:,0]) and l.min()>=-1e-8 and np.diff(l,axis=1).max()<=1e-8
            if not sigma:
                assert np.array_equal(p,base) and np.array_equal(l,need) and np.array_equal(u,original)
            lost=[]
            for i in range(50):
                seed=23000+i
                r=ref[arm,sigma,seed]
                path,_=flight(p[i],u[i],nodes[i])
                d=closest(path,nodes[i])
                done=l[i,-1]<=1e-8
                old=need[i,-1]<=1e-8
                assert done.sum()==int(r["done"])==int(r["found"])
                assert (d[done]<=600+1e-8).all()
                assert abs(100*(1-l[i,-1].sum()/l[i,0].sum())-float(r["service"]))<1e-7
                miss=d[~done]
                lost.extend(miss)
                delta=np.linalg.norm(p[i]-base[i],axis=1).max()
                rows.append(dict(arm=arm,sigma=sigma,seed=seed,done=done.sum(),miss=len(miss),
                                 within=(miss<=600+1e-8).sum(),minimum=miss.min() if len(miss) else "",
                                 gain=(done&~old).sum(),loss=(old&~done).sum(),max_m=delta))
                for j in np.flatnonzero((done!=old)|(~done&(d<=600+1e-8))):
                    changes.append(dict(arm=arm,sigma=sigma,seed=seed,node=j+1,before=int(old[j]),
                                        after=int(done[j]),distance=d[j]))
            part=rows[-50:]
            print(arm,sigma,len(lost),[sum(r[k] for r in part) for k in ("within","gain","loss")],
                  np.percentile(lost,[0,50,95]),np.percentile([r["max_m"] for r in part],[50,95,100]))
    print(changes)
    for name,data in (("pairs",rows),("changes",changes)):
        with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=data[0])
            w.writeheader()
            w.writerows(data)


if __name__=="__main__":
    main()
