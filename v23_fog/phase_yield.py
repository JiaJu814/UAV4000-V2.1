"""Phase yield on verified E37 replays, before-action phase attribution."""
from .audit_e37 import DOC, csv, np, read, ARMS, BASE
from .public import PublicEnv

OUT=DOC.parent/"E46_yield"
NAMES=("interior","north","corner")


def replay(arm,c,i,r,corner):
    e=PublicEnv(split="dev")
    e.reset(seed=i+23000)
    p=e._plant
    counts=np.zeros((3,4),dtype=int)
    for t,a in enumerate(c["actions"][i],1):
        phase=2 if (p.pos==4000).all() else int(p.pos[1]>=3995)
        old=p.covered_cells,p.discovered.sum(),p.radio.last
        e.step(a)
        assert np.array_equal(p.pos,c["pos"][i,t])
        assert np.array_equal(np.where(p.discovered,p.left_s,p._required_s),c["left"][i,t])
        counts[phase]+=[1,p.covered_cells-old[0],p.discovered.sum()-old[1],int(p.radio.last>old[2])]
    assert counts[2,0]==corner and p.done
    assert tuple(counts.sum(0)[:3])==(600,r["covered_cells"],r["found_nodes"])
    return counts


def main():
    with (next(DOC.parent.glob("E41_*/pairs.csv"))).open(encoding="utf-8-sig") as f:
        ref={(r["arm"],int(r["seed"])):int(r["corner"]) for r in csv.DictReader(f)}
    rows=[]
    for arm in ARMS:
        with np.load(BASE/arm/"replay40.npz") as f:
            c=dict(f)
        dev=read(BASE/arm/"logs"/f"D04-{arm}-42"/"dev.json")[0]["rows"]
        totals=[]
        for i,r in enumerate(dev):
            assert r["map_seed"]==23000+i
            counts=replay(arm,c,i,r,ref[arm,i+23000])
            totals.append(counts)
            for name,(n,cells,found,polls) in zip(NAMES,counts):
                rows.append(dict(seed=i+23000,arm=arm,phase=name,steps=n,cells=cells,
                                 found=found,polls=polls,yield100=100*cells/n if n else "",
                                 found100=100*found/n if n else ""))
        sums=np.sum(totals,axis=0)
        print(arm,sums,100*sums[:,1:3]/sums[:,:1])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
