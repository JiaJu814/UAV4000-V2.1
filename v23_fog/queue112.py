"""Five-second single-link accounting, offline only."""
from .first111 import replay, summary, PREV, OUT as SOURCE, queue, CACHE, np, csv

OUT=SOURCE.parent/"E112_queue"


def audit(r,p,frame,start):
    n=r["node"]
    if start:
        demand,ack=frame.service.astype(float).T
        r.update(over=int(np.maximum(0,demand-ack).sum()>5),
                 left=p.left_s[n],rx=p.rx_s,q=p.query_s)
    else:
        target=r["left"]-p.left_s[n]
        other=p.rx_s-r["rx"]-target
        query=p.query_s-r["q"]
        idle=5-target-other-query
        assert min(target,other,query,idle)>=-1e-7
        assert abs((p.ack[n]-r["left"]+p.left_s[n])-(p._required_s[n]-r["left"]))<1e-7
        r.update(target=target,other=other,query=query,idle=idle)


def read(path):
    with (path/"pairs.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    rows=[]
    refs=[r for r in read(SOURCE) if r["sigma"]=="0"]
    with queue.exclusive(),np.load(CACHE.parent/"E102/sweep.npz") as f:
        a=f["actions"]
        for ref,base in zip(read(PREV),refs,strict=True):
            rr=replay(ref,0,a,audit)
            assert ref["seed"]==base["seed"] and all(int(base[k])==v for k,v in summary(rr).items())
            late=[r for r in rr if r["late"]]
            out=dict(seed=ref["seed"],n=len(rr),late=len(late),tp=sum(r["over"] for r in late),
                     fp=sum(r["over"] for r in rr if not r["late"]))
            for flag in (0,1):
                group=[r for r in late if r["outside"]==flag]
                tag="out" if flag else "in"
                out[tag+"_n"]=len(group)
                out[tag+"_compete"]=sum(r["other"]>1e-7 for r in group)
                for k in ("target","other","query","idle"):
                    out[tag+"_"+k]=sum(r[k] for r in group)
            rows.append(out)
    print({k:round(sum(r[k] for r in rows),6) for k in list(rows[0])[1:]})
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
