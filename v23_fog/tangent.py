"""Paired north-edge displacement after first entry. No policy execution."""
from .residence import OUT as PRIOR
from .audit_e37 import csv, np, DOC, BASE, ARMS, read

OUT=DOC.parent/"E39_tangent"


def paths():
    with (PRIOR/"pairs.csv").open(encoding="utf-8-sig") as f:
        first={(r["arm"],int(r["seed"])):int(r["first"]) for r in csv.DictReader(f)}
    assert len(first)==100
    maps={}
    for arm in ARMS:
        dev,=read(BASE/arm/"logs"/f"D04-{arm}-42"/"dev.json")
        assert len(dev["rows"])==50 and dev["steps"]==12000
        for seed,r in enumerate(dev["rows"],23000):
            assert seed==r["map_seed"] and maps.setdefault(seed,r["map_hashes"])==r["map_hashes"]
            p=np.array(r["path_m"])
            assert p.shape==(601,2) and np.isfinite(p).all()
            i=first[arm,seed]
            assert np.all(p[i:,1]>=3995) and np.all(p[:i,1]<3995)
            yield arm,seed,p,i


def metrics(p,i):
    x=p[i:,0]
    corner=np.flatnonzero((x<=5)|(x>=3995))
    tail=p[-121:]
    span=np.linalg.norm(np.ptp(tail,axis=0))
    arc=np.linalg.norm(np.diff(tail,axis=0),axis=1).sum()
    return dict(first=i,total=np.abs(np.diff(x)).sum(),net=x[-1]-x[0],
                corner=i+corner[0] if len(corner) else 0,
                end=int(x[-1]>=3995)-int(x[-1]<=5),span=span,arc=arc,
                stall=int(span<=5),loop=int(span<=250 and arc>=max(300,3*span)))


def main():
    rows=[dict(seed=s,arm=a,**metrics(p,i)) for a,s,p,i in paths()]
    for a in ARMS:
        rr=[r for r in rows if r["arm"]==a]
        print(a,[(k,float(np.mean([r[k] for r in rr]))) for k in ("total","net")],
              [sum(r[k]>0 for r in rr) for k in ("corner","end","stall","loop")],
              sum(r["end"]<0 for r in rr),sum(r["net"]>0 for r in rr))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
