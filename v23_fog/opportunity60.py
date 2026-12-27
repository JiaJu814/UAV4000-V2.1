"""Count opportunities using prior partial service only."""
from .slide59 import ARMS, BASE, DOC, csv, np, load

OUT=DOC.parent/"E60_opportunity"


def measure(p,left,a):
    assert p.shape==(601,2) and left.shape==(601,20) and a.shape==(600,2)
    assert np.isfinite(a).all() and np.diff(left,axis=0).max()<=1e-8 and left.min()>=-1e-8
    active=((left[:-1]>1e-8)&(left[0]-left[:-1]>1e-8)).any(1)
    north=p[:-1,1]>=3995
    up=a[:,1]>0
    done=(left[:-1]>1e-8)&(left[1:]<=1e-8)
    after=np.maximum.accumulate(north)
    r=dict(never=int(not active.any()),before=int(done[~after].sum()),after=int(done[after].sum()))
    for name,m in (("near",north),("away",~north)):
        r[name]=int(m.sum())
        r[name+"_active"]=int((m&active).sum())
        r[name+"_up"]=int((m&active&up).sum())
        r[name+"_empty"]=int(not (m&active).any())
    return r


def main():
    rows=[]
    maps={}
    for arm in ARMS:
        for exp,file in (("E37","replay40.npz"),("E57","replay57.npz")):
            records,p,l,n=load(arm,exp,file)
            with np.load(BASE.parent/exp/arm/file) as d:
                actions=d["actions"]
            assert actions.shape==(50,600,2)
            for i,record in enumerate(records):
                assert maps.setdefault(i,record["map_hashes"])==record["map_hashes"]
                r=measure(p[i],l[i],actions[i])
                assert r["before"]+r["after"]==record["collected_nodes"]
                rows.append(dict(seed=i+23000,arm=arm,exp=exp,**r))
            print(arm,exp,{k:sum(x[k] for x in rows[-50:]) for k in r})
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
