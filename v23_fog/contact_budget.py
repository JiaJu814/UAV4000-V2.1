"""E54. Reconstruct the service order on actual receive subpaths."""
from v22_fog.polling import subpath
from .contact import np, csv, BASE, OUT as SRC, PublicEnv, serve

OUT=SRC.parent/"E54_budget"


def replay_order(times,path,plant,j,totals):
    left=plant.left_s.copy()
    ids=np.flatnonzero(plant.discovered & (left>0))
    inside=serve(times,path,plant._targets[j:j+1],600.,np.array([10.]))
    if not plant.discovered[j] or not left[j]:
        totals["post" if plant.discovered[j] else "pre"]+=inside
        return None
    targets=plant._targets[ids]
    for dt,x,y in zip(np.diff(times),path[:-1],path[1:],strict=True):
        v=y-x
        a=v@v
        diff=x-targets
        b=diff@v
        c=np.sum(diff**2,axis=1)-600**2
        root=np.sqrt(np.maximum(b*b-a*c,0))
        if a<1e-18:
            lo,hi=np.zeros(len(ids)),(c<=1e-9).astype(float)
        else:
            lo,hi=np.clip((-b-root)/a,0,1),np.clip((-b+root)/a,0,1)
        bounds=np.unique(np.r_[lo,hi])
        for start,end in zip(bounds[:-1],bounds[1:]):
            present=ids[(lo<=start)&(hi>=end)]
            busy=(end-start)*dt
            for k in sorted(present,key=lambda k:(left[k],k)):
                if left[k]<=0:
                    continue
                used=min(left[k],busy)
                if j in present:
                    category="post" if not left[j] else ("served" if k==j else "competition")
                    totals[category]+=used
                left[k]-=used
                if left[k]<1e-10:
                    left[k]=0
                busy-=used
                if busy<=0:
                    break
            if j in present and busy>0:
                assert left[j]<1e-6
                totals["post"]+=busy
    return left


def audit(row):
    i=int(row["seed"])-23000
    j=int(row["node"])-1
    env=PublicEnv(split="dev")
    env.reset(seed=i+23000)
    p=env._plant
    actual_query=0.
    advance=p.poll.advance
    def observe_window(times,path,lengths):
        nonlocal actual_query
        window=advance(times,path,lengths)
        if window and window.duration>0:
            args=subpath(times,path,window.start_s,window.end_s)
            actual_query+=serve(*args,p._targets[j:j+1],600.,np.array([10.]))
        return window
    p.poll.advance=observe_window
    orig=p._receive
    totals=dict(pre=0.,served=0.,competition=0.,post=0.)
    def receive(times,path):
        expected=replay_order(times,path,p,j,totals)
        result=orig(times,path)
        if expected is not None:
            assert np.max(np.abs(expected-p.left_s))<1e-6
        return result
    p._receive=receive
    filename=row["arm"]+"-"+row["mode"]+".npz"
    with np.load(BASE.parent/row["source"]/filename) as f:
        d={k:f[k][i] for k in f.files}
    assert np.array_equal(p._required_s,d["left"][0]) and np.array_equal(p._targets,d["nodes"])
    for t,u in enumerate(d["actions"],1):
        env.step(u)
        assert np.array_equal(p.pos,d["pos"][t])
        assert np.array_equal(np.where(p.discovered,p.left_s,p._required_s),d["left"][t])
    assert abs(totals["served"]-float(row["received"]))<1e-6
    query=float(row["inside"])-sum(totals.values())
    assert query>=-1e-6 and abs(query-actual_query)<1e-6
    return dict(row,**totals,query=max(0.,query))


def main():
    with (SRC/"pairs.csv").open(encoding="utf-8-sig") as f:
        rows=[audit(r) for r in csv.DictReader(f)]
    assert len(rows)==4
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
