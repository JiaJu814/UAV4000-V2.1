"""Assisted geometry only. No ACK, target positions or task success inputs."""
from uav_cont.config import DT_S, V_MAX_MS, A_MAX_MS2, BASE_LAND_RADIUS_M
from .windows87 import trajectory
from .prefix92 import CACHE, ARMS, csv, np, OUT as SRC

OUT=SRC.parent/"E97_home"
START=470
BRAKE=5


def valid_xy(xy):
    x=np.asarray(xy,dtype=float)
    if x.shape!=(2,) or not np.isfinite(x).all() or (x<0).any() or (x>4000).any():
        raise ValueError("invalid public position")
    return x


def commands(xy):
    x=valid_xy(xy)
    displacement=np.array([5.,5.])-x
    slots=max(4,int(np.ceil(np.linalg.norm(displacement)/50)))
    cruise=displacement/(50*slots)
    ramp=np.arange(1,5)/4
    scale=np.concatenate((ramp,np.ones(slots-4),1-ramp))
    return scale[:,None]*cruise


class Home:
    def __init__(self):
        self.index=0
        self.plan=None

    def step(self,xy):
        valid_xy(xy)
        if self.index==BRAKE:
            self.plan=commands(xy)
        j=self.index-BRAKE
        self.index+=1
        return self.plan[j].copy() if self.plan is not None and j<len(self.plan) else np.zeros(2)


def check(kind,key,x,v):
    controller=Home()
    brake=flight=0
    for t in range(600-START):
        a=controller.step(x.astype(np.float32))
        assert np.isfinite(a).all() and np.linalg.norm(a)<=1+1e-10
        _,path,v,hit=trajectory(x,v,a)
        x=path[-1]
        if t<BRAKE:
            brake+=int(hit)
            if t==BRAKE-1:
                assert np.linalg.norm(v)<1e-8
        else:
            flight+=int(hit)
    used=BRAKE+len(controller.plan)
    assert used<=130 and not flight and np.linalg.norm(v)<1e-8 and np.linalg.norm(x)<=20
    return dict(kind=kind,key=key,used=used,brake_hits=brake,flight_hits=flight,
                radius=np.linalg.norm(x),error=np.linalg.norm(x-5.),speed=np.linalg.norm(v))


def main():
    assert (DT_S,V_MAX_MS,A_MAX_MS2,BASE_LAND_RADIUS_M)==(2.5,20.,2.,20.)
    for bad in ([0,np.nan],[-1,0],[1],[4001,1],[1,np.inf]):
        try:
            commands(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    rows=[]
    points=[[0,0],[4000,0],[0,4000],[4000,4000],[2000,2000],[5,5],[0,2000],[4000,2000],[2000,4000]]
    for i,point in enumerate(points):
        for k in range(9):
            v=20*np.array([np.cos(k*np.pi/4),np.sin(k*np.pi/4)]) if k<8 else np.zeros(2)
            rows.append(check("synthetic",i*9+k,np.array(point,dtype=float),v))
    for arm in ARMS:
        with np.load(CACHE/f"{arm}-margin.npz") as f:
            p,a=f["pos"],f["actions"]
        for i in range(50):
            v=np.zeros(2)
            for t in range(START):
                _,path,v,_=trajectory(p[i,t],v,a[i,t])
                assert np.array_equal(path[-1],p[i,t+1])
            rows.append(check(arm,i+23000,p[i,START],v))
    for kind in ("synthetic",*ARMS):
        group=[r for r in rows if r["kind"]==kind]
        print(kind,len(group),sum(r["brake_hits"]>0 for r in group),
              max(r["used"] for r in group),max(r["error"] for r in group),max(r["radius"] for r in group))
    assert len(rows)==181
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
