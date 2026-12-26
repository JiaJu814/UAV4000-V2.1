"""Matched noisy replays of the frozen E05 solver."""
import csv
import json
import numpy as np
from .multistart import OUT as PREVIOUS, METHODS, replay, write_table, PREV

OUT=PREVIOUS.parent/"E06_noise"


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    total=[]
    for sigma in (2,5):
        with (PREV/"errors.csv").open(encoding="utf-8-sig") as f:
            prior={(int(r["seed"]),int(r["node"])):r for r in csv.DictReader(f) if int(r["sigma"])==sigma}
        rows=[r for m in range(21000,21050) for r in replay(m,prior,sigma)]
        known={(r["seed"],r["node"]) for r in rows}
        assert len(rows)==234 and len(prior)==250
        assert known=={k for k,r in prior.items() if r["grid"]!="NA"}
        for k in METHODS:
            a=np.array([r[k] for r in rows])
            total.append(dict(sigma=sigma,method=k,n=len(a),median=float(np.median(a)),
                p95=float(np.percentile(a,95)),within=int((a<=100).sum()),
                rescued=sum(r["one2"]>100>=r[k] for r in rows),
                regressed=sum(r[k]>100>=r["one2"] for r in rows)))
        for seed,i in sorted(set(prior)-known):
            rows.append(dict.fromkeys(rows[0],"NA")|dict(seed=seed,node=i))
        write_table(OUT/f"paired_{sigma}.csv",rows)
    write_table(OUT/"summary.csv",total)
    print(total)


if __name__=="__main__":
    main()
