"""Post-hoc age concentration. Never provide true geometry to an actor."""
from .slide59 import ARMS, BASE, DOC, csv, np, load
from .public61 import OUT as SOURCE, measure

OUT=DOC.parent/"E62_stale"


def stale(age,p,n,left,threshold):
    m=(age>threshold)&(p[:-1,1,None]>=3995)
    i,j=np.where(m)
    d=np.linalg.norm(p[i]-n[j],axis=1)
    ids=np.unique(j)
    return dict(seconds=threshold,count=len(i),targets=len(ids),
                unfinished=int((left[-1,ids]>1e-8).sum()),within=int((d<=600).sum()))


def main():
    with (SOURCE/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["exp"],r["arm"],int(r["seed"]),r["zone"]):r for r in csv.DictReader(f)}
    assert len(ref)==400
    rows=[]
    for arm in ARMS:
        for exp,file in (("E37","replay40.npz"),("E57","replay57.npz")):
            records,p,l,n=load(arm,exp,file)
            root=BASE.parent/exp/arm
            with np.load(root/"age61.npz") as d:
                age=d["age"]
            with np.load(root/file) as d:
                actions=d["actions"]
            assert age.shape==(50,600,20) and np.isfinite(age).all()
            assert np.all((age==-1)|(age>=0))
            assert np.all((age<0)|(l[:,:-1]>0))
            for i,r in enumerate(records):
                seed=r["map_seed"]
                for m in measure(p[i],l[i],actions[i],age[i]):
                    check=ref[exp,arm,seed,m["zone"]]
                    assert all(str(v)==check[k] for k,v in m.items())
                for threshold in (30,60,120):
                    rows.append(dict(seed=seed,exp=exp,arm=arm,
                                     **stale(age[i],p[i],n[i],l[i],threshold)))
            for t in (30,60,120):
                rr=[r for r in rows[-150:] if r["seconds"]==t and r["count"]]
                print(arm,exp,t,[(r["seed"],r["count"],r["targets"],r["unfinished"],r["within"]) for r in rr])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
