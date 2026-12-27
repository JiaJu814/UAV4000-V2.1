"""Full-flight cell revisits. Entry into an old cell excludes consecutive stays."""
from .reflection import BASE, OUT as SRC, ARMS, MODES, csv, np

OUT=SRC.parent/"E48_revisit"


def counts(pos,width):
    k=4000//width
    bins=np.minimum((pos//width).astype(int),k-1)
    ids=bins[:,0]*k+bins[:,1]
    changes=np.count_nonzero(np.diff(ids))
    unique=len(np.unique(ids))
    back=changes+1-unique
    return changes,unique,back


def main():
    assert counts(np.array([[0,0],[0,0],[100,0],[0,0]]),100)==(2,2,1)
    assert counts(np.array([[3999,4000],[4000,4000]]),100)==(0,1,0)
    with (SRC/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],r["mode"],int(r["seed"])):r for r in csv.DictReader(f)}
    rows=[]
    for arm in ARMS:
        for mode in MODES:
            with np.load(BASE.parent/"E47"/f"{arm}-{mode}.npz") as d:
                pos,left=d["pos"],d["left"]
                assert np.all(d["steps"]==600) and np.all((pos>=0)&(pos<=4000))
                if not rows:
                    targets,needs=d["nodes"],left[:,0]
                assert np.array_equal(targets,d["nodes"]) and np.array_equal(needs,left[:,0])
            for i,p in enumerate(pos):
                r=ref[arm,mode,23000+i]
                assert int(r["collected"])==(left[i,-1]<=1e-8).sum()
                assert abs(float(r["service"])-100*(1-left[i,-1].sum()/needs[i].sum()))<1e-5
                span=np.linalg.norm(np.ptp(p[-121:],axis=0))
                arc=np.linalg.norm(np.diff(p[-121:],axis=0),axis=1).sum()
                assert int(r["stall"])==(span<=5)
                assert int(r["loop"])==(span<=250 and arc>=max(300,3*span))
                for w in (50,100,200):
                    n,u,b=counts(p,w)
                    rows.append(dict(seed=i+23000,arm=arm,mode=mode,width=w,changes=n,
                                     unique=u,back=b,rate=100*b/n if n else "",stay=100*(600-n)/600))
            for w in (50,100,200):
                a=[r for r in rows[-150:] if r["width"]==w]
                print(arm,mode,w,round(sum(r["unique"] for r in a)/50,2),
                      round(100*sum(r["back"] for r in a)/sum(r["changes"] for r in a),2),
                      round(sum(r["stay"] for r in a)/50,2),sum(not r["changes"] for r in a))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
