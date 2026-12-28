"""Compare terminal movement and requested velocity on archived flights."""
from .audit_e126 import BASE, DOC, ARMS, np
from .bearing113 import read,save,trajectory,queue

OUT=DOC.parent/"E127_pin"


def audit(r,p,a):
    v=np.zeros(2)
    hits=[]
    for i,u in enumerate(a):
        _,path,v,hit=trajectory(p[i],v,u)
        assert np.array_equal(path[-1],p[i+1])
        hits.append(hit)
    assert sum(hits)==int(r["walls"]) and np.linalg.norm(np.ptp(p[-121:],axis=0))<=5
    x=p[-121:-1]
    u=a[-120:]
    speed=20*np.minimum(1,np.linalg.norm(u,axis=1))
    h=np.array(hits[-120:])
    outward=(((x==4000)&(u>0))|((x==0)&(u<0))).any(1)
    return dict(seed=r["seed"],arm=r["arm"],speed=speed.mean(),
                arc=np.linalg.norm(np.diff(p[-121:],axis=0),axis=1).sum(),
                wall=h.sum(),unbroken=int(h.all()),outward=outward.sum(),
                east=(x[:,0]==4000).sum(),north=(x[:,1]==4000).sum(),
                west=(x[:,0]==0).sum(),south=(x[:,1]==0).sum(),
                pinned=int((h&(speed>1)).sum()>=114))


if __name__=="__main__":
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            with np.load(BASE/arm/"replay126.npz") as f:
                p,a=f["pos"],f["actions"]
            group=[r for r in read(DOC) if r["arm"]==arm]
            assert len(group)==50
            rr=[audit(r,p[int(r["seed"])-23000],a[int(r["seed"])-23000]) for r in group]
            print(arm,{k:float(np.mean([r[k] for r in rr])) for k in list(rr[0])[2:]})
            rows.extend(rr)
    save(rows,OUT)
