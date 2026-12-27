"""Single-transition controls from the same pre-action state. Never step a policy."""
from uav_cont.geometry import trajectory
from .tangent import paths
from .audit_e37 import ARMS, BASE, DOC, csv, np, read

OUT=DOC.parent/"E41_clip"


def move(p,v,a):
    _,path,v1,wall=trajectory(p,v,a,2.5,20.,2.)
    return path,v1,wall


def inspect(p,a):
    v=np.zeros(2)
    count=hit=still=zero=reverse=rest=0
    for x,y,u in zip(p[:-1],p[1:],a,strict=True):
        path,v1,wall=move(x,v,u)
        if not np.array_equal(path[-1],y):
            raise ValueError("position mismatch")
        if (x==4000).all():
            count+=1
            rest+=int(not v.any())
            hit+=int(wall)
            still+=int((path==x).all())
            zero+=int((move(x,v,np.zeros(2))[0]==x).all())
            reverse+=int((move(x,v,-u)[0][-1]<4000).any())
        v=v1
    return dict(corner=count,rest=rest,hit=hit,still=still,zero=zero,reverse=reverse)


def approach(p,nodes,left):
    d=np.linalg.norm(p[:-1,None]-nodes,axis=2)
    d[left[:-1]<=1e-8]=np.inf
    target=d.argmin(1)
    start=d.min(1)
    ok=np.isfinite(start)&(start>100)
    end=np.linalg.norm(p[1:]-nodes[target],axis=1)
    return (start[ok]-end[ok]).sum(),ok.sum()*2.5


def main():
    rows=[]
    cache={a:dict(np.load(BASE/a/"replay40.npz")) for a in ARMS}
    dev={a:read(BASE/a/"logs"/f"D04-{a}-42"/"dev.json")[0]["rows"] for a in ARMS}
    for k in ("nodes","left"):
        x,y=(cache[a][k] for a in ARMS)
        assert np.array_equal(x,y) if k=="nodes" else np.array_equal(x[:,0],y[:,0])
    for a,s,p,_ in paths():
        i=s-23000
        c=cache[a]
        assert np.array_equal(p,c["pos"][i]) and c["actions"][i].shape==(600,2)
        left=c["left"][i]
        r=dev[a][i]
        frac=1-left[-1].sum()/left[0].sum()
        assert abs(frac-r["service_fraction"])<1e-7
        assert (left[-1]<=1e-8).sum()==r["collected_nodes"]<20 and not r["success"]
        dist,secs=approach(p,c["nodes"][i],left)
        rows.append(dict(seed=s,arm=a,**inspect(p,c["actions"][i]),service=100*frac,
                         meters=dist,seconds=secs))
    for a in ARMS:
        sums={k:sum(float(r[k]) for r in rows if r["arm"]==a) for k in list(rows[0])[2:]}
        print(a,sums,sums["meters"]/sums["seconds"],sum(r["corner"]>0 for r in rows if r["arm"]==a))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()

