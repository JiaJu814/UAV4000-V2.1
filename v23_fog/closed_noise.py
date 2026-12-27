"""E50. Frozen closed-loop comparison, with an offline-only signal observer."""
import json
from .reflection import run, torch, queue, BASE, OUT as SRC, ARMS, csv, np
from .radio_availability import locate

OUT=SRC.parent/"E50_closed_noise"
CACHE=BASE.parent/"E50"
MODES=("none","latched")


def condition(arm,mode,sigma):
    folder=CACHE/str(sigma)
    path=folder/f"{arm}-{mode}.json"
    if path.exists():
        return json.loads(path.read_text())
    first={}
    def capture(i,t,histories):
        for j,h in enumerate(histories):
            if len(h)==4:
                first.setdefault((i,j),(t,h))
    rows=run(arm,mode,sigma=sigma,capture=capture)
    with np.load(folder/f"{arm}-{mode}.npz") as f:
        nodes=f["nodes"]
        left=f["left"]
    with np.load(BASE.parent/"E47"/f"{arm}-{mode}.npz") as f:
        assert np.array_equal(nodes,f["nodes"]) and np.array_equal(left[:,0],f["left"][:,0])
    scores=[]
    for (i,j),(t,h) in first.items():
        point=locate(h)
        error=None if point is None else float(np.linalg.norm(point-nodes[i,j]))
        scores.append(dict(seed=i+23000,node=j+1,step=t,error=error,pending=int(left[i,t,j]>1e-8)))
    for row in rows:
        group=[r for r in scores if r["seed"]==row["seed"]]
        vals=[r["error"] for r in group if r["error"] is not None]
        row.update(sigma=sigma,four=len(group),valid=len(vals),close=sum(x<=100 for x in vals),
                   pending=sum(r["pending"] for r in group))
    result=dict(rows=rows,scores=scores)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(path)
    return result


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    summary=[]
    with queue.exclusive():
        for sigma in (2,5):
            for arm in ARMS:
                for mode in MODES:
                    result=condition(arm,mode,sigma)
                    rr=result["rows"]
                    assert [r["seed"] for r in rr]==list(range(23000,23050))
                    assert all((r["sigma"],r["arm"],r["mode"])==(sigma,arm,mode) for r in rr)
                    rows.extend(rr)
                    if mode=="none":
                        ref=rr
                    diff=np.array([r["collected"]-c["collected"] for r,c in zip(rr,ref)])
                    errors=[s["error"] for s in result["scores"] if s["error"] is not None]
                    def total(key):
                        return sum(r[key] for r in rr)
                    stat=dict(sigma=sigma,arm=arm,mode=mode,better=int((diff>0).sum()),worse=int((diff<0).sum()),
                              median=float(np.median(errors)),p95=float(np.percentile(errors,95)),
                              approach=total("meters")/total("seconds"),
                              **{k:total(k) for k in ("win","full","valid","four","pending","close","steps")},
                              **{k:total(k)/50 for k in ("collected","service","edge","energy","coverage")})
                    summary.append(stat)
                    print(sigma,arm,mode,[stat[k] for k in ("win","full","better","worse","valid","pending","close")],
                          [round(stat[k],3) for k in ("median","p95","collected","coverage","edge","energy")],
                          set(r["reason"] for r in rr),flush=True)
    for name,data in (("pairs",rows),("summary",summary)):
        with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=data[0])
            w.writeheader()
            w.writerows(data)


if __name__=="__main__":
    main()
