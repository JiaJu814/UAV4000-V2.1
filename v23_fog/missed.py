"""Offline closest distance to the actual within-step polyline, not just endpoints."""
from .clip_audit import move, BASE, ARMS, np, csv
from .service_window import OUT as PREV

OUT=PREV.parent/"E45_missed"


def closest(path,nodes):
    d=np.diff(path,axis=0)
    q=nodes[:,None]-path[:-1]
    norm=(d*d).sum(1)
    scale=np.divide(np.einsum("ijk,jk->ij",q,d),norm,out=np.zeros(q.shape[:2]),where=norm>0)
    residual=q-np.clip(scale,0.,1.)[:,:,None]*d
    return np.sqrt(np.einsum("ijk,ijk->ij",residual,residual).min(1))


def flight(p,u,nodes):
    v=np.zeros(2)
    parts=[]
    for x,y,a in zip(p[:-1],p[1:],u,strict=True):
        path,v,_=move(x,v,a)
        assert np.array_equal(y,path[-1])
        parts.append(path[1:])
    return np.vstack([p[0],*parts]),parts


def main():
    assert np.allclose(closest(np.array([[0,0],[0,0],[2,0]]),np.array([[1,3],[-1,0],[3,0]])),[3,1,1])
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],int(r["seed"]),int(r["node"])):r for r in csv.DictReader(f)}
    rows=[]
    for arm in ARMS:
        with np.load(BASE/arm/"replay40.npz") as f:
            c=dict(f)
        for i in range(50):
            p,u,n=(c[k][i] for k in ("pos","actions","nodes"))
            path,parts=flight(p,u,n)
            for j,d in enumerate(closest(path,n)):
                r=ref[arm,i+23000,j+1]
                found=int(int(r["t1"])>0)
                assert not found or d<=600+1e-8
                rows.append(dict(seed=i+23000,arm=arm,node=j+1,found=found,done=r["done"],
                                 distance=d,within=int(d<=600+1e-8),near=int(abs(d-600)<=1)))
                if found and r["done"]=="0":
                    t=int(r["t1"])
                    after=np.vstack([p[t],*parts[t:]])
                    print("exception",arm,i,j,t,np.linalg.norm(p[t]-n[j]),closest(after,n[j:j+1]),
                          c["left"][i,[0,t,-1],j],np.linalg.norm(p[-1]-n[j]))
        lost=[r for r in rows if r["arm"]==arm and not r["found"]]
        print(arm,len(lost),sum(r["within"] for r in lost),sum(r["near"] for r in lost),
              np.percentile([r["distance"] for r in lost],[0,50,95]))
    assert len(rows)==len(ref)==2000
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()

