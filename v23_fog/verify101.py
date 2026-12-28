"""Independent terminal ledger with the offline audit disabled."""
from .scan100 import np, csv, CACHE, OUT as PREV, PublicEnv, queue

OUT=PREV.parent/"E101_verify"


def verify(r,sigma,actions,path,nodes,need):
    seed=int(r["seed"])
    e=PublicEnv(split="dev",sigma=sigma)
    p=e._plant
    e.reset(seed=seed)
    assert not p.audit and np.array_equal(p._targets,nodes) and np.array_equal(p._required_s,need)
    initial=p.remaining
    first=full=None
    noise=[]
    for t,u in enumerate(actions,1):
        previous=p.radio.last
        obs,reward,term,trunc=e.step(u)
        assert np.isfinite(reward) and np.array_equal(p.pos,path[t])
        if p.radio.last>previous:
            for j,h in enumerate(p.radio.history):
                if h and h[-1].time_s==p.radio.last:
                    reading=h[-1]
                    d=np.linalg.norm(nodes[j]-[reading.uav_x,reading.uav_y])
                    noise.append(reading.dbm+40+20*np.log10(max(1.,d)))
        if first is None and p.discovered.all():
            first=p.radio.last
        if full is None and p.discovered.all() and not (p.left_s>0).any():
            full=t
        if term or trunc:
            break
    assert term and not trunc and p.reason=="success" and t==int(r["steps"])
    assert p.discovered.all() and (p.left_s==0).all() and p.remaining>=0
    assert np.linalg.norm(p.pos)<=20 and np.linalg.norm(path[t-1])>20
    assert abs(first-float(r["first_s"]))<1e-7 and full<=t
    assert np.isfinite(noise).all() and np.std(noise)>0
    assert abs(p.rx_s-float(r["rx_s"]))<1e-7 and abs(p.rx_s-need.sum())<1e-7
    assert abs(p.landing_energy_j-p.spec.landing_energy_j)<1e-7 and p.landing_energy_j>0
    parts=dict(takeoff=p.spec.takeoff_energy_j,flight=p.flight_energy_j,rx=p.rx_energy_j,
               query=p.query_energy_j,landing=p.landing_energy_j)
    total=sum(parts.values())
    assert abs(total-1000*float(r["energy_kJ"]))<1e-6 and abs(p.remaining-1000*float(r["left_kJ"]))<1e-6
    assert abs(initial+parts["takeoff"]-total-p.remaining)<1e-6
    return dict(seed=seed,sigma=sigma,steps=t,found_s=first,full_step=full,full_s=2.5*full,
                speed=np.linalg.norm(p.vel),radius=np.linalg.norm(p.pos),noise_sd=np.std(noise),
                left_J=p.remaining,win=int(p.reason=="success"),**parts)


def main():
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref=list(csv.DictReader(f))
    assert [int(r["seed"]) for r in ref]==list(range(23000,23050))
    with np.load(CACHE.parent/"E100/sweep.npz") as f:
        actions,path=f["actions"],f["pos"]
    with np.load(CACHE/"independent-margin.npz") as f:
        nodes,need=f["nodes"],f["left"][:,0]
    rows=[]
    with queue.exclusive():
        for sigma in (2,5):
            sub=[verify(r,sigma,actions,path,nodes[i],need[i]) for i,r in enumerate(ref)]
            rows.extend(sub)
            print(sigma,{k:np.round(np.percentile([r[k] for r in sub],[0,50,100]),5).tolist()
                        for k in ("full_s","speed","noise_sd","landing","flight","rx","query","takeoff")},flush=True)
    for a,b in zip(rows[:50],rows[50:],strict=True):
        assert all(a[k]==b[k] for k in a if k not in ("sigma","noise_sd"))
        assert abs(a["noise_sd"]*2.5-b["noise_sd"])<1e-8
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
