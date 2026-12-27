"""E49: per-axis sign changes using E47 positions, not target velocities."""
from .reflection import BASE, OUT as SRC, ARMS, MODES, csv, np

OUT=SRC.parent/"E49_reversal"


def flips(delta,eps):
    signs=np.sign(delta[np.abs(delta)>=eps])
    return np.count_nonzero(np.diff(signs))


def check():
    for delta,n in [([1,2,3],0),([0,0],0),([1,-1,1,-1],3),([1,0,-1],1),
                    ([.1,-.09,.1],0),([.1,-.1],1)]:
        assert flips(np.array(delta),.1)==n


def main():
    check()
    with (SRC/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],r["mode"],int(r["seed"])):r for r in csv.DictReader(f)}
    assert len(ref)==300
    rows=[]
    for arm in ARMS:
        for mode in MODES:
            with np.load(BASE.parent/"E47"/f"{arm}-{mode}.npz") as d:
                paths=d["pos"]
                assert np.all(d["steps"]==600) and paths.shape==(50,601,2)
                assert np.isfinite(paths).all()
            for i,p in enumerate(paths):
                r=ref[arm,mode,23000+i]
                tail=p[-121:]
                span=np.linalg.norm(np.ptp(tail,axis=0))
                arc=np.linalg.norm(np.diff(tail,axis=0),axis=1).sum()
                assert int(r["steps"])==600 and int(r["stall"])==(span<=5)
                assert int(r["loop"])==(span<=250 and arc>=max(300,3*span))
                row=dict(seed=23000+i,arm=arm,mode=mode,stall=r["stall"],loop=r["loop"])
                for name,segment in (("all",p),("tail",tail)):
                    for axis,x in zip("xy",segment.T):
                        row[f"{name}_{axis}_m"]=x[-1]-x[0]
                        for cm in (1,10,100):
                            row[f"{name}_{axis}_{cm}"]=flips(np.diff(x),cm/100)
                rows.append(row)
            g=rows[-50:]
            def avg(k):
                return round(float(np.mean([r[k] for r in g])),2)
            print(arm,mode,[(k,avg(k)) for k in ("all_x_10","all_y_10","tail_x_10","tail_y_10","tail_x_m","tail_y_m")],
                  [round(avg(f"tail_x_{cm}")+avg(f"tail_y_{cm}"),2) for cm in (1,10,100)])
            if mode=="instant":
                for loop in ("0","1"):
                    v=[r["tail_x_10"]+r["tail_y_10"] for r in g if r["loop"]==loop]
                    if v:
                        print(loop,len(v),min(v),max(v))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
