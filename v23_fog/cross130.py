"""Compare two residual correlations with identical model and innovations."""
from .sample129 import OUT as PREV,run,torch,queue,table,save,np,ARMS

OUT=PREV.parent/"E130_cross"


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            native=[r for r in table(PREV) if r["arm"]==arm]
            crossed=run(arm,OUT,.85 if arm=="independent" else 0.)
            group=[]
            for b,r in zip(native,crossed,strict=True):
                assert int(b["seed"])==r["seed"] and int(b["steps"])==r["steps"]==600
                lo,hi=(b,r) if arm=="independent" else (r,b)
                row=dict(seed=r["seed"],arm=arm)
                for k in ("far_pct","stall","loop","walls","found","nodes","win"):
                    row[k+"_0"]=float(lo[k])
                    row[k+"_85"]=float(hi[k])
                group.append(row)
            for k in ("loop","walls","nodes","win"):
                d=[r[k+"_85"]-r[k+"_0"] for r in group]
                print(arm,k,"higher,lower,same",sum(x>0 for x in d),sum(x<0 for x in d),d.count(0.))
            rows.extend(group)
    save(rows,OUT)
