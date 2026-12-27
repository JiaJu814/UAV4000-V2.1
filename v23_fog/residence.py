"""Separate early arrival from residence on paired E37 development maps."""
from .audit_e37 import csv, np, DOC, BASE, ARMS, read

OUT=DOC.parent/"E38_residence"


def main():
    with (DOC/"pairs.csv").open() as f:
        ref={(r["arm"],int(r["seed"])):float(r["edge"]) for r in csv.DictReader(f)}
    assert len(ref)==100
    maps={}
    rows=[]
    for arm in ARMS:
        dev,=read(BASE/arm/"logs"/f"D04-{arm}-42"/"dev.json")
        assert len(dev["rows"])==50
        for seed,r in enumerate(dev["rows"],23000):
            assert seed==r["map_seed"] and maps.setdefault(seed,r["map_hashes"])==r["map_hashes"]
            p=np.array(r["path_m"])[1:]
            assert p.shape==(600,2) and np.isfinite(p).all()
            north=p[:,1]>=3995
            other=(np.minimum(p,4000-p).min(axis=1)<=5)&~north
            first=np.flatnonzero(north)[0]+1
            outside=(~north[first-1:]).sum()
            exits=(north[:-1]&~north[1:]).sum()
            assert north.sum()==601-first-outside
            assert north.sum()+other.sum()==round(6*ref[arm,seed])
            rows.append(dict(seed=seed,arm=arm,first=first,north=north.sum(),outside=outside,
                             exits=exits,other=other.sum()))
    for k in ("first","north","outside","exits","other"):
        a,b=np.array([r[k] for r in rows]).reshape(2,50)
        print(k,a.mean(),b.mean(),(b-a).mean(),(b<a).sum(),(b>a).sum(),(a==0).sum(),(b==0).sum())
    with (OUT/"pairs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
