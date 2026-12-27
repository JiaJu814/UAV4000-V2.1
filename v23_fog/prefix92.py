"""Compare coverage at identical query trigger distances, using only E91 logs."""
from .margin91 import OUT as PREV, BASE, ARMS, csv, np
from .windows87 import PollingState, trajectory, in_lens
from v22_fog.coverage import update_coverage

OUT=PREV.parent/"E92_prefix"
CACHE=BASE.parent/"E91"


def series(d,i,r):
    p,a,n=d["pos"][i],d["actions"][i],d["nodes"][i]
    assert d["steps"][i]==int(r["steps"])==600
    poll=PollingState()
    v=np.zeros(2)
    found=np.zeros(20,dtype=bool)
    covered=np.zeros((400,400),dtype=bool)
    seq=[]
    for t,u in enumerate(a):
        times,path,v,_=trajectory(p[t],v,u,2.5,20.,2.)
        assert np.array_equal(path[-1],p[t+1])
        w=poll.advance(times,path)
        if w is not None and w.q_end is not None:
            assert poll.next_trigger_m==100*(len(seq)+1)
            found|=in_lens(n,w.q_start,w.q_end,600.)
            update_coverage(covered,w.q_start,w.q_end,600.)
            seq.append((int(covered.sum()),int(found.sum())))
    assert abs(seq[-1][0]/1600-float(r["coverage"]))<1e-7
    assert seq[-1][1]==int(r["found"]) and int((d["left"][i,-1]<=1e-8).sum())==int(r["collected"])
    return poll.distance_m,seq


def main():
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],r["mode"],int(r["seed"])):r for r in csv.DictReader(f)}
    rows=[]
    for arm in ARMS:
        data={}
        for mode in ("latched","margin"):
            with np.load(CACHE/f"{arm}-{mode}.npz") as f:
                data[mode]=dict(f)
            assert all(np.isfinite(x).all() for x in data[mode].values())
        assert np.array_equal(data["latched"]["nodes"],data["margin"]["nodes"])
        for i in range(50):
            seed=23000+i
            (la,a),(lb,b)=[series(d,i,ref[arm,m,seed]) for m,d in data.items()]
            k=min(len(a),len(b))
            row=dict(arm=arm,seed=seed,strict_m=la,early_m=lb,strict_q=len(a),early_q=len(b),common=k)
            for j,name,unit in ((0,"area",1600),(1,"found",1)):
                total=b[-1][j]-a[-1][j]
                prefix=b[k-1][j]-a[k-1][j]
                extra=(b[-1][j]-b[k-1][j])-(a[-1][j]-a[k-1][j])
                assert total==prefix+extra
                for suffix,value in (("total",total),("prefix",prefix),("extra",extra)):
                    row[name+"_"+suffix]=value/unit
            rows.append(row)
        print(arm,{k:round(float(np.mean([r[k] for r in rows[-50:]])),5)
                   for k in list(row)[2:]},sum(r["area_prefix"]>0 for r in rows[-50:]))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
