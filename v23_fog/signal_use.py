"""E51, public strength only. No input from reference trajectories."""
from .reflection import OUT as SRC, BASE, csv, np, run, torch, queue, ARMS

OUT=SRC.parent/"E51_signal_use"
MODES=("none","latched")


class ConstantSignal:
    def __init__(self):
        self.first=np.zeros(50,dtype=int)

    def __call__(self,i,t,frame):
        x=frame.radio.copy()
        mask=x[:,:,4]>0
        if mask.any() and not self.first[i]:
            self.first[i]=t+1
        x[:,:,0][mask]=-90.
        assert np.array_equal(x[~mask],frame.radio[~mask])
        assert np.array_equal(x[:,:,1:],frame.radio[:,:,1:])
        assert (x[:,:,0][mask]==-90.).all()
        return frame._replace(radio=x)


def compare(arm,mode,ref):
    mask=ConstantSignal()
    rows=run(arm,mode,constant=mask)
    filename=f"{arm}-{mode}.npz"
    with np.load(BASE.parent/"E47"/filename) as a,np.load(BASE.parent/"E51"/filename) as b:
        p,q=a["pos"],b["pos"]
        u,v=a["actions"],b["actions"]
        assert np.array_equal(a["nodes"],b["nodes"])
        assert np.array_equal(a["left"][:,0],b["left"][:,0])
        for i,row in enumerate(rows):
            n=min(int(a["steps"][i]),int(b["steps"][i]))
            first=int(mask.first[i])
            pre=first-1 if first else n
            assert np.array_equal(p[i,:pre+1],q[i,:pre+1])
            assert np.array_equal(u[i,:pre],v[i,:pre])
            different=np.flatnonzero((u[i,:n]!=v[i,:n]).any(1))
            dist=np.linalg.norm(p[i,:n+1]-q[i,:n+1],axis=1)
            base=ref[arm,mode,row["seed"]]
            row.update(first=first,change=int(different[0]+1) if len(different) else 0,
                       max_m=dist.max(),delta=row["collected"]-int(base["collected"]),
                       cov_pp=row["coverage"]-float(base["coverage"]),
                       service_pp=row["service"]-float(base["service"]),
                       energy_kj=row["energy"]-float(base["energy"]))
    changes=[r["delta"] for r in rows]
    print(arm,mode,sum(x>0 for x in changes),sum(x<0 for x in changes),
          sum(r["change"]>0 for r in rows),sum(r["change"]==r["first"]>0 for r in rows),
          np.percentile([r["max_m"] for r in rows],[50,95,100]),
          {k:round(float(np.mean([r[k] for r in rows])),5)
           for k in ("collected","coverage","cov_pp","service_pp","energy_kj","full","win")},
          set(r["reason"] for r in rows),flush=True)
    return rows


def main():
    with (SRC/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],r["mode"],int(r["seed"])):r for r in csv.DictReader(f)}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        rows=[r for arm in ARMS for mode in MODES for r in compare(arm,mode,ref)]
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
