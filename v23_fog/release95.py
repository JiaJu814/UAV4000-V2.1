"""Offline-only public ACK release check. Never used to declare mission success."""
from .margin91 import Reflect, np, csv, OUT as SRC
from .windows87 import trajectory
from .prefix92 import CACHE

OUT=SRC.parent/"E95_release"


def appears_complete(service):
    if (service.shape!=(20,2) or service.dtype!=np.float32 or not np.isfinite(service).all()
            or (service<0).any() or (service[:,1]>service[:,0]).any()):
        raise ValueError("invalid public service")
    return bool((service[:,0]>0).all() and (service[:,1]==service[:,0]).all())


class Release:
    def __init__(self):
        self.reflect=Reflect("margin")

    def reset(self):
        self.reflect.reset()

    def __call__(self,xy,a,service):
        if not appears_complete(service):
            return self.reflect(xy,a)
        if xy.shape!=(2,) or a.shape!=(2,) or not np.isfinite([xy,a]).all():
            raise ValueError("invalid action")
        self.reset()
        return a.copy()


def check():
    full=np.full((20,2),3.,np.float32)
    c=Release()
    xy=np.array([100.,100.])
    a=np.array([-1.,-1.])
    for pair in ((0,0),(3,2),(3,np.nextafter(np.float32(3),np.float32(0)))):
        x=full.copy()
        x[0]=pair
        assert np.array_equal(c(xy,a,x),-a)
    for pair in ((0,1),(3,4),(3,np.nan),(-1,-1)):
        x=full.copy()
        x[0]=pair
        try:
            c(xy,a,x)
        except ValueError:
            continue
        raise AssertionError(pair)
    assert np.array_equal(c(xy,a,full),a) and (c.reflect.sign==1).all()
    c(xy,a,np.zeros_like(full))
    c.reset()
    assert (c.reflect.sign==1).all()
    raw=full.astype(float)
    raw[0,1]-=5e-8
    assert raw[0,0]>raw[0,1] and appears_complete(raw.astype(np.float32))
    v=np.zeros(2)
    for t in range(30):
        u=c(xy,a,full)
        _,path,v,_=trajectory(xy,v,u)
        xy=path[-1]
        if np.linalg.norm(xy)<=20:
            print("scripted return",t+1,"rounded partial reproduced")
            return
    raise AssertionError("synthetic return")


if __name__=="__main__":
    check()
    rows=[]
    for arm in ("independent","persistent"):
        with np.load(CACHE/f"{arm}-margin.npz") as f:
            l=f["left"]
            assert np.isfinite(l).all() and np.diff(l,axis=1).max()<=1e-8
            for i,left in enumerate(l):
                done=int((left[-1]<=1e-8).sum())
                # Giving every node its full demand can only add release opportunities.
                upper=np.stack((np.broadcast_to(left[0],left.shape),left[0]-left),axis=2).astype(np.float32)
                assert not any(appears_complete(x) for x in upper)
                rows.append(dict(arm=arm,seed=i+23000,done=done,missing=20-done))
        print(arm,max(r["done"] for r in rows[-50:]))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
