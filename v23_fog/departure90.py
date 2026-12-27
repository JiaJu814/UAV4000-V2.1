"""Split distinct footprint cells by distance at first complete interrogation."""
from .outside89 import OUT as SOURCE, PollingState, trajectory, update_coverage
from .slide59 import ARMS, BASE, csv, np, load

OUT=SOURCE.parent/"E90_departure"


def audit(r,p,a,ref):
    mask=np.zeros((520,520),dtype=bool)
    v=np.zeros(2)
    poll=PollingState()
    seconds=0.
    values=[]
    inside=outside=0
    for t,u in enumerate(a):
        times,path,v,_=trajectory(p[t],v,u,2.5,20.,2.)
        assert np.array_equal(path[-1],p[t+1])
        w=poll.advance(times,path)
        if w is None:
            continue
        seconds+=w.duration
        if w.q_end is None:
            continue
        assert poll.next_trigger_m==(len(values)+1)*100
        update_coverage(mask,w.q_start,w.q_end,600.)
        new=mask[60:-60,60:-60].sum()
        ext=mask.sum()-new
        distance=np.minimum(w.q_end,4000-w.q_end).min()
        values.append((new-inside,ext-outside,distance,distance<600))
        inside,outside=new,ext
    assert abs(poll.distance_m-r["distance_m"])<1e-6 and abs(seconds-r["query_s"])<1e-7
    assert inside==r["covered_cells"] and outside==round(float(ref["outside_pp"])*1600)
    assert len(values)==int(ref["queries"]) and len(values)>7
    data=np.array(values)
    assert np.isfinite(data).all() and data.min()>=0
    row=dict(near_pct=100*data[:,3].mean(),late_pct=100*data[7:,1].sum()/outside)
    for k,b in (("base",data[:1]),("early",data[1:7]),("late",data[7:])):
        row.update({k+"_in":int(b[:,0].sum()),k+"_out":int(b[:,1].sum()),
                    k+"_m":b[:,2].mean(),k+"_near":100*b[:,3].mean()})
    return row


def main():
    rows=[]
    with (SOURCE/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],r["exp"],int(r["seed"])):r for r in csv.DictReader(f)}
    for arm in ARMS:
        for exp in ("E73","E83"):
            file="replay"+exp[1:]+".npz"
            rec,p,_,_=load(arm,exp,file)
            with np.load(BASE.parent/exp/arm/file) as f:
                a=f["actions"]
            assert np.isfinite(a).all() and a.shape==(50,600,2)
            for i,r in enumerate(rec):
                d=audit(r,p[i],a[i],ref[arm,exp,23000+i])
                rows.append(dict(arm=arm,exp=exp,seed=23000+i,**d))
            print(arm,exp,sum(v["late_pct"]>50 for v in rows[-50:]),
                  {k:round(float(np.mean([v[k] for v in rows[-50:]])),3) for k in d})
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
