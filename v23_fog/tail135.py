"""Paired tail of absolute differences between localization errors."""
from .fixed134 import OUT as PREV,save,np
from .bearing113 import read

OUT=PREV.parent/"E135_tail"


def main():
    data=read(PREV)
    assert len(data)==len({(r["arm"],r["seed"],r["node"]) for r in data})==575
    rows=[]
    for arm,n in (("independent",194),("persistent",381)):
        group=[r for r in data if r["arm"]==arm]
        assert len(group)==n
        for sigma in (0,2,5):
            diff=np.array([abs(float(r[f"fixed{sigma}"])-float(r[f"closed{sigma}"])) for r in group])
            assert np.isfinite(diff).all() and (sigma or diff.max()<1e-7)
            idx=np.flatnonzero(diff>100)
            worst=group[diff.argmax()]
            rows.append(dict(arm=arm,sigma=sigma,n=n,p95=np.percentile(diff,95),max_m=diff.max(),
                             above100=len(idx),pct=100*len(idx)/n,maps=len({group[i]["seed"] for i in idx}),
                             worst_seed=worst["seed"] if sigma else "",node=worst["node"] if sigma else ""))
            print(*rows[-1].values())
    save(rows,OUT)


if __name__=="__main__":
    main()
