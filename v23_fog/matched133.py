"""Compare the same node identities, retaining maps without common estimates."""
from .noise132 import CACHE, DOC, OUT as PREV, ARMS, np, read, csv
from .bearing113 import save

OUT=PREV.parent/"E133_matched"


def group(arm):
    with (PREV/"noise.csv").open(encoding="utf-8-sig") as f:
        refs=[r for r in csv.DictReader(f) if r["arm"]==arm]
    data=[]
    for sigma,b in zip((0,2,5),refs,strict=True):
        c=read(CACHE/arm/f"sigma{sigma}.json")
        assert c["digest"]==read(DOC/"evidence.json")[arm]["actor"]
        d={(r["seed"],r["node"]):r for r in c["scores"]}
        assert len(d)==len(c["scores"])==int(b["seen4"]) and int(b["sigma"])==sigma
        assert all(23000<=i<23050 and 1<=n<=20 for i,n in d)
        valid={k:r for k,r in d.items() if r["error"] is not None}
        assert len(valid)==int(b["valid"])
        assert np.isclose(np.median([r["error"] for r in valid.values()]),float(b["median"]))
        data.append(valid)
    common=set.intersection(*(set(d) for d in data))
    rows=[]
    for i in range(23000,23050):
        keys=sorted(k for k in common if k[0]==i)
        row=dict(arm=arm,seed=i,n=len(keys))
        for s,d in zip((0,2,5),data,strict=True):
            row[f"only_or_partial{s}"]=sum(k[0]==i and k not in common for k in d)
            row[f"median{s}"]=np.median([d[k]["error"] for k in keys]) if keys else ""
            if s:
                row[f"tick_changed{s}"]=sum(d[k]["tick"]!=data[0][k]["tick"] for k in keys)
                row[f"worse{s}"]=sum(d[k]["error"]>data[0][k]["error"] for k in keys)
                row[f"map_worse{s}"]=int(row[f"median{s}"]>row["median0"]) if keys else 0
        rows.append(row)
    print(arm,len(common),sum(r["n"]>0 for r in rows),
          {k:sum(r[k] for r in rows) for k in list(rows[0])[3:] if "median" not in k})
    return rows


if __name__=="__main__":
    save([r for arm in ARMS for r in group(arm)],OUT)
