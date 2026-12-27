"""Audit collection swaps and geometric contact on the paired E47/E51 flights."""
from .signal_use import BASE, OUT as SRC, ARMS, MODES, csv, np
from .missed import flight,closest

OUT=SRC.parent/"E52_node_pairs"


def inspect(a,b,i,ref):
    p,q=a["pos"][i],b["pos"][i]
    n=a["nodes"][i]
    assert np.array_equal(n,b["nodes"][i])
    assert np.array_equal(a["left"][i,0],b["left"][i,0])
    assert a["steps"][i]==b["steps"][i]==600
    da=closest(flight(p,a["actions"][i],n)[0],n)
    db=closest(flight(q,b["actions"][i],n)[0],n)
    need=a["left"][i,0]
    x,y=a["left"][i,-1],b["left"][i,-1]
    done=x<=1e-8
    after=y<=1e-8
    assert (da[done]<=600+1e-8).all() and (db[after]<=600+1e-8).all()
    gain=after&~done
    loss=done&~after
    assert after.sum()==int(ref["collected"]) and gain.sum()-loss.sum()==int(ref["delta"])
    assert abs(100*(x-y).sum()/need.sum()-float(ref["service_pp"]))<1e-5
    partial=(x<need-1e-8)&~done
    partial_b=(y<need-1e-8)&~after
    return dict(gain=gain.sum(),loss=loss.sum(),swap=int(gain.any() and gain.sum()==loss.sum()),
                partial_a=partial.sum(),partial_b=partial_b.sum(),
                partial_delta_s=(need-y)[partial_b].sum()-(need-x)[partial].sum(),
                changed_partial=int(((partial|partial_b)&(abs(x-y)>1e-8)).sum()),
                mean_abs_m=abs(da-db).mean(),max_abs_m=abs(da-db).max(),
                crossed=int(((da<=600)!=(db<=600)).sum()),
                changed_cross=int(((gain|loss)&((da<=600)!=(db<=600))).sum())),(da,db,x,y)


def main():
    with (SRC/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],r["mode"],int(r["seed"])):r for r in csv.DictReader(f)}
    rows=[]
    detail=[]
    for arm in ARMS:
        for mode in MODES:
            filename=f"{arm}-{mode}.npz"
            with np.load(BASE.parent/"E47"/filename) as a,np.load(BASE.parent/"E51"/filename) as b:
                old,new=dict(a),dict(b)
            for i in range(50):
                r,d=inspect(old,new,i,ref[arm,mode,i+23000])
                rows.append(dict(seed=i+23000,arm=arm,mode=mode,**r))
                for j,col in enumerate(zip(*d)):
                    detail.append([i+23000,arm,mode,j+1,*col])
            print(arm,mode,{k:round(float(sum(row[k] for row in rows[-50:])),4) for k in r})
    assert len(detail)==4000 and len(rows)==200
    with (BASE.parent/"E51"/"node_pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","arm","mode","node","old_m","new_m","old_left_s","new_left_s"])
        w.writerows(detail)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
