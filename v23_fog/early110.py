"""Count remaining service at each first actionable observation."""
from .timing109 import OUT as PREV, Progress, PublicEnv, CACHE, queue, csv, np

OUT=PREV.parent/"E110_early"


def main():
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        refs=[r for r in csv.DictReader(f) if r["sigma"]=="0"]
    rows=[]
    with queue.exclusive(),np.load(CACHE.parent/"E102/sweep.npz") as f:
        a=f["actions"]
        for ref in refs:
            env=PublicEnv(split="dev")
            p=env._plant
            frame=env.reset(seed=int(ref["seed"]))
            policy=Progress()
            j=holds=0
            hits={}
            gaps=[]
            for _ in range(600):
                wait=policy(frame,j,holds)
                frame,_,term,trunc=env.step(np.zeros(2) if wait else a[j])
                j+=int(not wait)
                holds+=int(wait)
                for n,h in enumerate(p.radio.history):
                    k=len(h)
                    if k and (n,k) not in hits:
                        hits[n,k]=int(p.left_s[n]>1e-8 and not p.done)
                        if k==2:
                            gaps.append(h[1].time_s-h[0].time_s)
                if term or trunc:
                    break
            assert p.reason=="success" and min(gaps)>5
            row=dict(seed=ref["seed"],minimum_gap_s=min(gaps),maximum_gap_s=max(gaps))
            for k in range(1,5):
                values=[v for (_,m),v in hits.items() if m==k]
                row[f"seen{k}"]=len(values)
                row[f"pending{k}"]=sum(values)
            assert row["seen4"]==int(ref["four"]) and row["pending4"]==int(ref["pending"])
            rows.append(row)
    print(min(r["minimum_gap_s"] for r in rows),max(r["maximum_gap_s"] for r in rows))
    print({k:sum(r[k] for r in rows) for k in list(rows[0])[3:]})
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
