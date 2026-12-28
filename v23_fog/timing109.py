"""Score first four readings offline, after the ACK controller acts."""
from .progress108 import OUT as PREV, Progress
from .cost107 import PublicEnv, CACHE, queue, np, csv
from .radio_availability import locate

OUT=PREV.parent/"E109_timing"


def replay(i,sigma,a,pos,ref):
    seed=23000+i
    env=PublicEnv(split="dev",sigma=sigma)
    p=env._plant
    frame=env.reset(seed=seed)
    policy=Progress()
    j=holds=0
    hits={}
    trace=[]
    for t in range(1,601):
        wait=policy(frame,j,holds)
        u=np.zeros(2) if wait else a[j]
        j+=int(not wait)
        holds+=int(wait)
        frame,_,term,trunc=env.step(u)
        assert np.linalg.norm(p.pos-pos[j])<1e-6
        trace.append((wait,p.remaining,p.rx_s,p.left_s.tobytes()))
        for n,h in enumerate(p.radio.history):
            if n not in hits and len(h)==4:
                hits[n]=(tuple(h),int(p.left_s[n]>1e-8 and not p.done))
        if term or trunc:
            break
    assert p.reason=="success" and t==int(ref["steps"]) and seed==int(ref["seed"])
    assert abs(p.remaining/1000-float(ref["left_kJ"]))<1e-8
    errors=[]
    linear=pending=0
    for n,(h,left) in hits.items():
        xy=np.array([(r.uav_x,r.uav_y) for r in h])
        linear+=int(np.linalg.matrix_rank(xy-xy[0],tol=1e-6)<2)
        pending+=left
        est=locate(h)
        if est is not None:
            errors.append(float(np.linalg.norm(est-p._targets[n])))
    assert np.isfinite(errors).all()
    return trace,errors,dict(seed=seed,sigma=sigma,win=1,four=len(hits),pending=pending,
                             linear=linear,estimated=len(errors),close=sum(x<=100 for x in errors),
                             median_m=np.median(errors) if errors else "")


def main():
    with (PREV/"pairs.csv").open(encoding="utf-8-sig") as f:
        refs=list(csv.DictReader(f))
    rows=[]
    counts={s:[] for s in (0,2,5)}
    with queue.exclusive(),np.load(CACHE.parent/"E102/sweep.npz") as f:
        a,pos=f["actions"],f["pos"]
        for i,ref in enumerate(refs):
            for sigma in counts:
                trace,err,row=replay(i,sigma,a,pos,ref)
                if sigma==0:
                    original=trace
                assert trace==original
                counts[sigma].extend(err)
                rows.append(row)
            if i%10==9:
                print(i+1,flush=True)
    for s,errors in counts.items():
        print(s,{k:sum(r[k] for r in rows if r["sigma"]==s) for k in list(rows[0])[2:-1]},
              np.percentile(errors,[50,90]))
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
