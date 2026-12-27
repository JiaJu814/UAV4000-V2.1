"""Paired development analysis of north-wall motion and actual service."""
from .slide59 import ARMS, BASE, DOC, csv, np, load, read, measure
from .slow74 import measure as motion
from .clip_audit import move

OUT=DOC.parent/"E84_wall"


def validated(arm,exp):
    file="replay"+exp[1:]+".npz"
    root=BASE.parent/exp/arm
    records,p,l,n=load(arm,exp,file)
    folder={"E73":"E73_zero_pilot","E83":"E83_norm_pilot"}[exp]
    dev=read(root/"logs"/f"D04-{arm}-42"/"dev.json")[0]
    assert dev["actor_sha256"]==read(DOC.parent/folder/"evidence.json")[arm]["actor"]
    with np.load(root/file) as z:
        a=z["actions"]
    assert a.shape==(50,600,2) and np.isfinite(a).all()
    assert l.min()>=-1e-8 and np.diff(l,axis=1).max()<=1e-8
    for i,r in enumerate(records):
        assert (l[i,-1]<=1e-8).sum()==r["collected_nodes"]
        v=np.zeros(2)
        for t,u in enumerate(a[i]):
            path,v,_=move(p[i,t],v,u)
            assert np.array_equal(path[-1],p[i,t+1])
    return records,p,l,n,a


def main():
    rows=[]
    for arm in ARMS:
        previous={}
        for exp in ("E73","E83"):
            rec,p,l,n,a=validated(arm,exp)
            for i,r in enumerate(rec):
                d=measure(p[i],l[i])
                d["horizontal"]=d.pop("net")
                d.update(motion(p[i],l[i]))
                stall=int(d["span"]<=5)
                if exp=="E73":
                    previous[i]=(r["map_hashes"],n[i],l[i,0],stall)
                hashes,nodes,need,old=previous[i]
                assert hashes==r["map_hashes"] and np.array_equal(n[i],nodes) and np.array_equal(l[i,0],need)
                rows.append(dict(seed=23000+i,arm=arm,exp=exp,stall=stall,changed=int(old and not stall),
                                 north=int((p[i,:,1]>=3995).any()),**d))
            for sub in (rows[-50:],[r for r in rows[-50:] if r["changed"]]):
                if sub:
                    print(arm,exp,len(sub),{k:round(float(np.mean([v[k] for v in sub])),5)
                          for k in ("north","exit100","slide","horizontal","net","meters","speed","slow",
                                    "rx_s","added","service_pp","stall","any_loop")},
                          "idle slides",sum(r["slide"] and r["rx_s"]<=1e-8 for r in sub),
                          "rx maps",sum(r["rx_s"]>1e-8 for r in sub))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
