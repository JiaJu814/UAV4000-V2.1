"""Replay existing development maps and pair the wait cost with E102."""
from .hold106 import hold, OUT as PREV
from .cluster105 import CACHE, PublicEnv, queue, np, csv

OUT=PREV.parent/"E107_cost"


def paired(out,controller):
    with (PREV.parent/"E102_stop/pairs.csv").open(encoding="utf-8-sig") as f:
        refs=list(csv.DictReader(f))
    assert [int(r["seed"]) for r in refs]==list(range(23000,23050))
    rows=[]
    with queue.exclusive(),np.load(CACHE.parent/"E102/sweep.npz") as f,np.load(CACHE/"independent-margin.npz") as g:
        a,pos=f["actions"],f["pos"]
        nodes,need=g["nodes"],g["left"][:,0]
        for i,ref in enumerate(refs):
            env=PublicEnv(split="dev")
            p=env._plant
            p.audit=True
            frame=env.reset(seed=int(ref["seed"]))
            assert np.array_equal(nodes[i],p._targets) and np.array_equal(need[i],p._required_s)
            j=holds=idle=0
            gain=0.
            for _ in range(600):
                wait=controller(frame,j,holds)
                u=np.zeros(2) if wait else a[j]
                j+=int(not wait)
                holds+=int(wait)
                rx=p.rx_s
                frame,reward,term,trunc=env.step(u)
                if wait:
                    idle+=int(p.rx_s==rx)
                    gain+=p.rx_s-rx
                assert np.linalg.norm(p.pos-pos[j])<1e-6 and np.isfinite([reward,p.remaining]).all()
                if term or trunc:
                    break
            assert p.done and p.stats.walls==0 and p.remaining>0 and j>=556
            r=p.stats.finish(p._info(p.visible()))
            assert np.linalg.norm(p.vel)<1e-6 and np.linalg.norm(p.pos)<20
            delta=r["total_energy_j"]/1000-float(ref["energy_kJ"])
            assert int(ref["win"])==1
            rows.append(dict(seed=ref["seed"],win=int(r["success"]),done=r["collected_nodes"],
                             steps=p.steps,holds=holds,idle=idle,wait_rx_s=gain,added_kJ=delta,
                             left_kJ=p.remaining/1000,radius=np.linalg.norm(p.pos),speed=np.linalg.norm(p.vel)))
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for key in list(rows[0])[1:]:
        v=np.array([r[key] for r in rows])
        print(key,np.count_nonzero(v),v.sum(),v.min(),v.mean(),v.max())
    print([(r["seed"],r["holds"]) for r in rows if r["holds"]])


if __name__=="__main__":
    paired(OUT,hold)
