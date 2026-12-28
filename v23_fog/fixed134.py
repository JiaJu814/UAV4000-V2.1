"""Isolate measurement noise on fixed saved action sequences."""
from math import log10
from .noise132 import BASE,CACHE,ARMS,read,np,locate,queue
from .matched133 import OUT as PREV,save
from .bearing113 import windows
from .history import Reading
from v22_fog.polling import in_lens

OUT=PREV.parent/"E134_fixed"


def audit(arm):
    data={s:{(r["seed"],r["node"]):r for r in read(CACHE/arm/f"sigma{s}.json")["scores"]} for s in (0,2,5)}
    with np.load(BASE/arm/"replay126.npz") as f:
        nodes,a=f["nodes"],f["actions"]
    rows=[]
    for i,(xy,actions) in enumerate(zip(nodes,a,strict=True)):
        seed=i+23000
        rng=np.random.default_rng([seed,2302])
        histories=[[] for _ in xy]
        for t,_,w in windows(actions):
            end=w.q_end
            for j in np.flatnonzero(in_lens(xy,w.q_start,end,600.)):
                z=float(rng.standard_normal())
                h=histories[j]
                if len(h)>=4:
                    continue
                level=-40.-20.*log10(max(1.,float(np.linalg.norm(xy[j]-end))))
                h.append(((t-1)*2.5+w.end_s,*end,level,z))
                if len(h)==4:
                    key=(seed,int(j)+1)
                    row=dict(arm=arm,seed=seed,node=j+1,tick=t)
                    for s,b in data.items():
                        est=locate([Reading(time,x,y,r+s*noise) for time,x,y,r,noise in h])
                        err=np.linalg.norm(est-xy[j])
                        if not s:
                            assert t==b[key]["tick"] and abs(err-b[key]["error"])<1e-7
                        row[f"fixed{s}"]=err
                        row[f"closed{s}"]=b[key]["error"]
                    rows.append(row)
            if all(histories):
                break
    assert set(data[0])=={(r["seed"],r["node"]) for r in rows}
    for s in data:
        x,y=np.array([(r[f"fixed{s}"],r[f"closed{s}"]) for r in rows]).T
        print(arm,s,len(rows),np.median(x),np.median(y),np.median(abs(x-y)),flush=True)
    return rows


if __name__=="__main__":
    with queue.exclusive():
        save([r for arm in ARMS for r in audit(arm)],OUT)
