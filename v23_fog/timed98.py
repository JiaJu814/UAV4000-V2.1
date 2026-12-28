"""Assisted home leg after verified E91 prefixes. No model updates or inference."""
from .home97 import ARMS, CACHE, Home, START, OUT as SRC, np, csv
from .public import PublicEnv
from .job import finish
from .ar_live import queue

OUT=SRC.parent/"E98_timed"


def simulate(arm,i,data,rule,record):
    env=PublicEnv(split="dev")
    frame=env.reset(seed=23000+i)
    p=env._plant
    assert np.array_equal(p._targets,data["nodes"][i])
    assert np.array_equal(p._required_s,data["left"][i,0])
    initial=p.remaining
    controller=Home()
    start=None
    reward=0.
    pos=[p.pos.copy()]
    left=[p._required_s.copy()]
    actions=[]
    for t in range(600):
        if start is None and rule(t,frame.own[:2]):
            start=t
            prefix=p.visible().completed
        u=data["actions"][i,t] if start is None else controller.step(frame.own[:2])
        frame,r,term,trunc=env.step(u)
        reward+=r
        pos.append(p.pos.copy())
        actions.append(u)
        left.append(np.where(p.discovered,p.left_s,p._required_s))
        if start is None:
            assert np.array_equal(p.pos,data["pos"][i,t+1])
            assert np.array_equal(left[-1],data["left"][i,t+1])
        if term or trunc:
            break
    assert p.done and start is not None and p.steps==len(actions)
    info=finish(p,reward)
    assert all(np.isfinite(x).all() for x in (pos,left,actions,reward,p.remaining))
    assert abs(initial+p.spec.takeoff_energy_j-p.remaining-info["total_energy_j"])<1e-5
    assert abs(p.rx_s-(left[0]-left[-1]).sum())<1e-6
    record.append((pos,left,actions))
    gap=p.remaining+info["landing_energy_j"]-p.spec.landing_energy_j
    distance=np.linalg.norm(p.pos)
    return dict(arm=arm,seed=i+23000,start=start,steps=p.steps,prefix=prefix,
                found=info["found_nodes"],done=info["collected_nodes"],full=int(info["full"]),
                win=int(info["success"]),reason=p.reason,radius=distance,margin_kJ=gap/1000,
                home=int(distance<=20 and gap>=0),paid=int(info["landing_energy_j"]>0),
                coverage=info["coverage"]*100,energy_kJ=info["total_energy_j"]/1000,
                service=100*info["service_fraction"],hover_s=info["hover_s"])


def run(out,rule):
    dest=CACHE.parent/out.name.split("_")[0]
    dest.mkdir(exist_ok=True)
    rows=[]
    with (SRC.parent/"E91_margin/pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],int(r["seed"])):r for r in csv.DictReader(f) if r["mode"]=="margin"}
    with queue.exclusive():
        for arm in ARMS:
            with np.load(CACHE/f"{arm}-margin.npz") as f:
                data=dict(f)
            record=[]
            for i in range(50):
                row=simulate(arm,i,data,rule,record)
                base=ref[arm,i+23000]
                row.update(orig_done=int(base["collected"]),orig_energy=float(base["energy"]),
                           orig_coverage=float(base["coverage"]))
                rows.append(row)
            sub=rows[-50:]
            delta=np.array([r["done"]-r["orig_done"] for r in sub])
            print(arm,set(r["reason"] for r in sub),sum(delta>0),sum(delta<0),
                  min(r["margin_kJ"] for r in sub),max(r["radius"] for r in sub),
                  {k:round(float(np.mean([r[k] for r in sub])),4) for k in row if k not in ("arm","reason")},flush=True)
            packed={f"{k}_{i}":v for i,triplet in enumerate(record)
                    for k,v in zip(("pos","left","actions"),triplet,strict=True)}
            np.savez_compressed(dest/f"{arm}.npz",**packed)
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run(OUT,lambda t,xy:t>=START)
