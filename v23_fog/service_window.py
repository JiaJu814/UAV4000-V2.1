"""Service opportunities left at each reply count, fixed trajectories only."""
from .radio_availability import OUT as PRIOR, PublicEnv, np, csv, BASE, ARMS
from .audit_e37 import read

OUT=PRIOR.parent/"E44_window"


def replay(arm,i,c,ref,orig):
    seed=23000+i
    env=PublicEnv(split="dev")
    env.reset(seed=seed)
    first=np.zeros((20,4),dtype=int)
    left=c["left"][i]
    for t,a in enumerate(c["actions"][i],1):
        obs,_,term,trunc=env.step(a)
        e=env._plant
        assert np.array_equal(e.pos,c["pos"][i,t]) and (term or trunc)==(t==600)
        assert np.array_equal(left[t],np.where(e.discovered,e.left_s,e._required_s))
        mask=obs.radio[:,:,4]>0
        first[(first==0)&mask]=t
    assert np.count_nonzero(first[:,0])==orig["found_nodes"]
    assert (left[-1]<=1e-8).sum()==orig["collected_nodes"]
    for j,times in enumerate(first):
        assert times[-1]==ref[arm,seed,j+1]
        row=dict(seed=seed,arm=arm,node=j+1,done=int(left[-1,j]<=1e-8),
                 remain=left[times[0],j] if times[0] else "")
        for n,t in enumerate(times,1):
            row[f"t{n}"]=t
            row[f"p{n}"]=int(0<t<600 and left[t,j]>1e-8)
        yield row


def main():
    with (PRIOR/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],int(r["seed"]),int(r["node"])):int(r["step"]) for r in csv.DictReader(f)}
    rows=[]
    for arm in ARMS:
        with np.load(BASE/arm/"replay40.npz") as f:
            c=dict(f)
        dev=read(BASE/arm/"logs"/f"D04-{arm}-42"/"dev.json")[0]["rows"]
        group=[r for i in range(50) for r in replay(arm,i,c,ref,dev[i])]
        print(arm,sum(r["done"] for r in group),
              [(sum(bool(r[f"t{k}"]) for r in group),sum(r[f"p{k}"] for r in group)) for k in range(1,5)],
              np.median([r["remain"] for r in group if r["t1"]]))
        rows.extend(group)
    assert len(rows)==2000
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()

