"""Synchronous dispersion across development maps at fixed weights."""
from .slide59 import ARMS, BASE, DOC, csv, np, load, read
from .clip_audit import move

OUT=DOC.parent/"E75_spread"


def spread(x):
    x=x.astype(float)
    d=np.linalg.norm(x-x.mean(0),axis=2)
    return d,np.sqrt(np.mean(d*d,axis=0))


def main():
    rows=[]
    maps={}
    for arm in ARMS:
        for exp,folder in (("E65","E65_axis_pilot"),("E73","E73_zero_pilot")):
            root=BASE.parent/exp/arm
            dev=read(root/"logs"/f"D04-{arm}-42"/"dev.json")[0]
            assert dev["actor_sha256"]==read(DOC.parent/folder/"evidence.json")[arm]["actor"]
            file="replay"+exp[1:]+".npz"
            records,p,l,n=load(arm,exp,file)
            with np.load(root/file) as z:
                a=z["actions"]
            assert a.shape==(50,600,2) and np.isfinite(a).all()
            assert l.min()>=-1e-8 and np.diff(l,axis=1).max()<=1e-8
            da,sa=spread(a)
            dp,sp=spread(p[:,1:])
            end=p[:,-1]
            dist=np.linalg.norm(end[:,None]-end[None,:],axis=2)
            for i,r in enumerate(records):
                assert maps.setdefault(i,r["map_hashes"])==r["map_hashes"]
                assert (l[i,-1]<=1e-8).sum()==r["collected_nodes"]
                v=np.zeros(2)
                for t,u in enumerate(a[i]):
                    path,v,_=move(p[i,t],v,u)
                    assert np.array_equal(path[-1],p[i,t+1])
                rows.append(dict(seed=23000+i,arm=arm,exp=exp,found=r["found_nodes"],
                                 done=r["collected_nodes"],duplicate=int((dist[i]==0).sum()>1),
                                 max_m=dist[i].max(),early_action=da[i,:120].mean(),
                                 late_action=da[i,-120:].mean(),early_m=dp[i,:120].mean(),
                                 late_m=dp[i,-120:].mean()))
            print(arm,exp,[(x[:120].mean(),x[-120:].mean(),x.max()) for x in (sa,sp)],
                  dist.max(),sum(r["duplicate"] for r in rows[-50:]),
                  [sorted(set(r[k] for r in rows[-50:])) for k in ("found","done")])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
