"""Recover only logged training positions. Unknown positions remain unknown."""
from .audit_e126 import BASE,DOC,ARMS,cp,make_job,read,json,np
from .bearing113 import queue,save

OUT=DOC.parent/"E128_exposure"


def audit(arm):
    root=BASE/arm
    key=f"D04-{arm}-42"
    folder=root/"checkpoints"/key
    prev,s=[cp.read_file(folder/name,make_job(arm).identity()) for name in ("previous.pt","resume.pt")]
    assert (prev["steps"],s["steps"],s["status"])==(10000,12000,"finished")
    assert len(s["episodes"])==16 and all(r["steps"]==600 for r in s["episodes"])
    trace={}
    meta={}
    for r in s["episodes"]:
        meta[r["lane"],0]=(r["map_seed"],600,r["collected_nodes"],int(r["success"]))
    for i,(job,state) in enumerate(s["flights"]["lanes"]):
        f=state["fields"]
        assert f["steps"]==150
        meta[i,1]=(job["seed"],150,int((f["discovered"]&(f["left_s"]==0)).sum()),"")
    assert len(meta)==32
    def insert(i,seed,t,path):
        phase=int(t>=600)
        assert meta[i,phase][0]==seed
        for j,xy in enumerate(reversed(path)):
            step=t-j-600*phase
            if step==0:
                assert not np.any(xy)
                continue
            assert 1<=step<=meta[i,phase][1] and np.isfinite(xy).all()
            k=(i,phase,step)
            assert trace.setdefault(k,tuple(xy))==tuple(xy)
    for line in (root/"logs"/key/"alerts.jsonl").read_text().splitlines():
        r=json.loads(line)
        assert r["steps"]%16==0 and len(r["path_m"])==121
        insert(r["lane"],r["map_seed"],r["steps"]//16,r["path_m"])
    for packet in (prev,s):
        for i,_,path,_ in packet["motion"]["lanes"]:
            job,state=packet["flights"]["lanes"][i]
            assert np.array_equal(state["fields"]["pos"],path[-1])
            insert(i,job["seed"],packet["steps"]//16,path)
    def row(split,i,n,done,win,p):
        edge=sum(min(*x,4000-x[0],4000-x[1])<=5 for x in p)
        far=sum(max(x)>=3995 for x in p)
        return dict(arm=arm,split=split,lane_or_dev=i,steps=n,observed=len(p),
                    unknown=n-len(p),edge=edge,far=far,done=done,win=win)
    rows=[]
    for (i,phase),(_,n,done,win) in sorted(meta.items()):
        p=[x for (lane,b,t),x in trace.items() if (lane,b)==(i,phase)]
        rows.append(row(("train_full","train_partial")[phase],i,n,done,win,p))
    for i,r in enumerate(read(root/"logs"/key/"dev.json")[0]["rows"]):
        assert r["map_seed"]==23000+i and len(r["path_m"])==601
        rows.append(row("dev",i,600,r["collected_nodes"],int(r["success"]),r["path_m"][1:]))
    for split in ("train_full","train_partial","dev"):
        g=[r for r in rows if r["split"]==split]
        print(arm,split,[sum(r[k] for r in g) for k in list(rows[0])[3:] if k!="win" or split!="train_partial"])
    return rows


if __name__=="__main__":
    with queue.exclusive():
        save([r for arm in ARMS for r in audit(arm)],OUT)
