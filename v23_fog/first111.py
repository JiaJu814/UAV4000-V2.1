"""First publicly observable RSSI versus delayed service on a frozen sweep."""
from .early110 import OUT as PREV, Progress, PublicEnv, CACHE, queue, csv, np
from .scan100 import trajectory

OUT=PREV.parent/"E111_first"
CUT=-40-20*np.log10(500.)


def replay(ref,sigma,a,audit=None):
    env=PublicEnv(split="dev",sigma=sigma)
    p=env._plant
    frame=env.reset(seed=int(ref["seed"]))
    policy=Progress()
    j=holds=0
    seen=set()
    active={}
    rows=[]
    for t in range(1,601):
        wait=policy(frame,j,holds)
        u=np.zeros(2) if wait else a[j]
        if active:
            _,path,_,_=trajectory(p.pos,p.vel,u)
            for node,r in active.items():
                r["outside"]|=int(np.any(np.linalg.norm(path-p._targets[node],axis=1)>600))
        frame,_,term,trunc=env.step(u)
        j+=int(not wait)
        holds+=int(wait)
        for node,r in list(active.items()):
            if t==r["step"]+2:
                r["late"]=int(p.left_s[node]>1e-8)
                if audit is not None:
                    audit(r,p,frame,False)
                rows.append(active.pop(node))
        for n in np.flatnonzero(frame.radio[:,0,4]):
            if n in seen:
                continue
            seen.add(n)
            if p.left_s[n]>1e-8 and not p.done:
                active[n]=dict(seed=ref["seed"],node=int(n),sigma=sigma,step=t,
                               weak=int(float(frame.radio[n,0,0])<=CUT),outside=0)
                if audit is not None:
                    audit(active[n],p,frame,True)
        if term or trunc:
            break
    assert p.reason=="success" and not active and len(rows)==int(ref["pending1"])
    return rows


def summary(rows):
    counts={}
    for weak in (0,1):
        sub=[r for r in rows if r["weak"]==weak]
        for key,group in (("all",sub),("outside",[r for r in sub if r["outside"]])):
            counts[f"w{weak}_{key}"]=len(group)
            counts[f"w{weak}_{key}_late"]=sum(r["late"] for r in group)
    return counts


def main():
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        refs=list(csv.DictReader(f))
    results=[]
    with queue.exclusive(),np.load(CACHE.parent/"E102/sweep.npz") as f:
        a=f["actions"]
        for i,ref in enumerate(refs):
            for s in (0,2,5):
                rows=replay(ref,s,a)
                outcome=[(r["node"],r["step"],r["outside"],r["late"]) for r in rows]
                if s==0:
                    original=outcome
                assert outcome==original
                results.append(dict(seed=ref["seed"],sigma=s,**summary(rows)))
            if i%10==9:
                print(i+1,flush=True)
    for s in (0,2,5):
        print(s,[sum(r[k] for r in results if r["sigma"]==s) for k in list(results[0])[2:]])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)


if __name__=="__main__":
    main()
