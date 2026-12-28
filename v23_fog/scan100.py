"""Precomputed traditional sweep. No target coordinates, measurements or policy inputs."""
from collections import Counter
from .home97 import trajectory, CACHE, csv, np
from .timed98 import PublicEnv, queue
from .deadline99 import OUT as PREV

OUT=PREV.parent/"E100_scan"


def route():
    return [(0,0),(150,500),(3850,500),(3850,1500),(150,1500),
            (150,2500),(3850,2500),(3850,3500),(150,3500),(5,5)]


def build(points,speed=17.):
    assert 0<speed<=20
    x=np.zeros(2)
    v=np.zeros(2)
    pos=[x]
    actions=[]
    for first,last in zip(points[:-1],points[1:],strict=True):
        d=np.subtract(last,first)
        slots=max(4,int(np.ceil(np.linalg.norm(d)/(2.5*speed))))
        ramp=np.arange(1,5)/4
        for fraction in np.r_[ramp,np.ones(slots-4),1-ramp]:
            u=d/(50*slots)*fraction
            _,path,v,hit=trajectory(x,v,u)
            assert not hit and np.linalg.norm(v)<=speed+1e-8
            x=path[-1]
            pos.append(x)
            actions.append(u)
        assert np.linalg.norm(x-last)<1e-6 and np.linalg.norm(v)<1e-8
    assert len(actions)<=600 and np.linalg.norm(x)<=20
    print("end of route",len(actions))
    while len(actions)<600:
        actions.append(np.zeros(2))
        pos.append(x)
    return np.array(actions),np.array(pos)


def evaluate(out,points,*,stationary_at=None):
    actions,pos=build(points)
    assert np.isfinite(actions).all() and np.isfinite(pos).all()
    dest=CACHE.parent/out.name.split("_")[0]
    dest.mkdir(exist_ok=True)
    rows=[]
    with queue.exclusive():
        with np.load(CACHE/"independent-margin.npz") as f:
            nodes,need=f["nodes"],f["left"][:,0]
        for i in range(50):
            e=PublicEnv(split="dev")
            p=e._plant
            p.audit=True
            e.reset(seed=23000+i)
            assert np.array_equal(nodes[i],p._targets) and np.array_equal(need[i],p._required_s)
            initial=p.remaining
            for t,u in enumerate(actions):
                _,reward,term,trunc=e.step(u)
                assert np.array_equal(p.pos,pos[t+1]) and np.isfinite([reward,p.remaining]).all()
                if term or trunc:
                    break
            assert p.done and p.stats.walls==0
            if stationary_at is not None:
                assert p.steps==stationary_at and np.linalg.norm(p.vel)<1e-6
                assert np.linalg.norm(pos[p.steps-1])>20>=np.linalg.norm(p.pos)
            r=p.stats.finish(p._info(p.visible()))
            assert abs(initial+p.spec.takeoff_energy_j-p.remaining-r["total_energy_j"])<1e-6
            assert (r["first_find20_s"] is not None)==(r["found_nodes"]==20)
            rows.append(dict(seed=i+23000,steps=p.steps,reason=p.reason,failure=r["failure"],
                             win=int(r["success"]),full=int(r["full"]),found=r["found_nodes"],
                             done=r["collected_nodes"],first_s=r["first_find20_s"],query=r["query_completed"],
                             repeat_pct=100*r["repeat_coverage"],coverage=100*r["coverage"],
                             service=100*r["service_fraction"],rx_s=p.rx_s,
                             energy_kJ=r["total_energy_j"]/1000,left_kJ=p.remaining/1000,
                             radius=np.linalg.norm(p.pos)))
            if stationary_at is not None:
                rows[-1]["terminal_mps"]=np.linalg.norm(p.vel)
        np.savez_compressed(dest/"sweep.npz",actions=actions,pos=pos)
    print(Counter(r["reason"] for r in rows),Counter(r["failure"] for r in rows))
    for k in list(rows[0])[4:]:
        values=[r[k] for r in rows if r[k] is not None]
        if values:
            print(k,len(values),np.round(np.array([min(values),np.mean(values),max(values)]),4))
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    evaluate(OUT,route())
