"""Synthetic maximum-demand stress cases, kept separate from dev results."""
from v22_fog.maps import map_hashes
from .scan100 import CACHE, PublicEnv, queue
from .dwell104 import OUT as PREV, np, csv

OUT=PREV.parent/"E105_cluster"


def layout(k):
    cells=[(3999-i%5,3999-i//5) for i in range(k)]
    rest=[(400+750*(i%5),500+1000*(i//5)) for i in range(20-k)]
    xy=np.array(cells+rest,float)
    need=np.full(20,5.)
    map_hashes(xy,need)
    assert len(set(cells+rest))==20
    return xy,need


def run(k,a,pos,controller=None,make=layout):
    env=PublicEnv()
    p=env._plant
    p.audit=True
    p._load_map=lambda seed:make(k)
    frame=env.reset(seed=21000)
    j=holds=0
    for _ in range(600):
        wait=controller is not None and controller(frame,j,holds)
        u=np.zeros(2) if wait else a[j]
        j+=int(not wait)
        holds+=int(wait)
        frame,reward,term,trunc=env.step(u)
        assert np.linalg.norm(p.pos-pos[j])<1e-6 and np.isfinite([reward,p.remaining]).all()
        if term or trunc:
            break
    assert p.done and p.stats.walls==0 and p.remaining>0 and j>=556
    r=p.stats.finish(p._info(p.visible()))
    assert p.discovered.all() and abs(p.left_s.sum()+p.rx_s-100)<1e-6
    assert np.linalg.norm(p.vel)<1e-6 and np.linalg.norm(p.pos)<20
    c=int((p.left_s[:k]==0).sum())
    return dict(k=k,found=r["found_nodes"],done=r["collected_nodes"],cluster_done=c,
                other_missed=20-k-(r["collected_nodes"]-c),lost_s=p.left_s.sum(),
                reason=p.reason,win=int(r["success"]),steps=p.steps,holds=holds,
                left_kJ=p.remaining/1000,radius=np.linalg.norm(p.pos))


def evaluate(out,controller=None,make=layout):
    with queue.exclusive(),np.load(CACHE.parent/"E102/sweep.npz") as f:
        a,pos=f["actions"],f["pos"]
        rows=[run(k,a,pos,controller,make) for k in range(1,21)]
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*(r[key] for key in ("k","cluster_done","other_missed","reason","steps","holds")),
              round(r["lost_s"],5),round(r["left_kJ"],4))


if __name__=="__main__":
    evaluate(OUT)
