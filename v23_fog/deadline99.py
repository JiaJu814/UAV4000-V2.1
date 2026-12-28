"""Distance-dependent transition to assisted return. No private task state."""
from .timed98 import run, OUT as PREV, CACHE, ARMS, np, csv
from .home97 import valid_xy, commands, BRAKE

OUT=PREV.parent/"E99_deadline"


def switch(t,xy):
    d=np.linalg.norm(valid_xy(xy)-5.)
    return 600-t<=max(4,int(np.ceil(d/50)))+14


def compare():
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        old={(r["arm"],int(r["seed"])):r for r in csv.DictReader(f)}
    with (OUT/"pairs.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    for arm in ARMS:
        sub=[r for r in rows if r["arm"]==arm]
        assert len(sub)==50
        with np.load(CACHE.parent/"E99"/f"{arm}.npz") as f:
            for i,r in enumerate(sub):
                assert int(r["seed"])==23000+i
                p=f[f"pos_{i}"]
                start=int(r["start"])
                assert next(t for t,x in enumerate(p) if switch(t,x.astype(np.float32)))==start
                t=start+BRAKE
                end=t+len(commands(p[t].astype(np.float32)))
                assert end<=600
                r["slack"]=600-end
                for k in ("done","hover_s","energy_kJ","coverage"):
                    r["delta_"+k]=float(r[k])-float(old[arm,23000+i][k])
        print(arm,[(k,round(float(np.mean([r["delta_"+k] for r in sub])),5))
                   for k in ("done","hover_s","energy_kJ","coverage")],
              sum(r["delta_done"]>0 for r in sub),sum(r["delta_done"]<0 for r in sub),
              np.percentile([int(r["start"]) for r in sub],[0,100]),min(r["slack"] for r in sub))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run(OUT,switch)
    compare()
