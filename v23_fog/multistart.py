"""D04 offline multi-start comparison. Never pass target coordinates to search."""
import csv
import json
import numpy as np
from .residual import CFG, SignalProbe, OUT as PREV, write_table

OUT=PREV.parent/"E05_multistart"
METHODS=("one2","four2","one02","four02")


def search(xy,rx):
    lo=np.maximum(0.,(xy-600).max(0))
    hi=np.minimum(4000.,(xy+600).min(0))

    def candidates(center=None,pitch=20.):
        if center is None:
            left,right=lo,hi
        else:
            left=np.maximum(lo,center-10*pitch)
            right=np.minimum(hi,center+10*pitch)
        axes=[np.arange(l,h+1e-9,pitch) for l,h in zip(left,right)]
        if center is not None:
            axes=[np.unique(np.append(a,c)) for a,c in zip(axes,center)]
        grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
        d2=np.square(grid[:,None,:]-xy).sum(2)
        keep=(d2<=600**2+1e-8).all(1)
        err=-40.-10.*np.log10(np.maximum(1.,d2[keep]))-rx
        score=np.square(err).sum(1)
        assert len(score) and np.isfinite(score).all()
        return grid[keep],score

    grid,scores=candidates()
    seeds=[]
    for i in np.argsort(scores,kind="stable"):
        if all(np.linalg.norm(grid[i]-p)>=60 for p in seeds):
            seeds.append(grid[i])
            if len(seeds)==4:
                break
    results={}
    for pitch,tag in [(2.,"2"),(.2,"02")]:
        refined=[]
        for seed in seeds:
            g,s=candidates(seed,pitch)
            i=s.argmin()
            refined.append((g[i],float(s[i])))
        results["one"+tag]=refined[0]
        results["four"+tag]=min(refined,key=lambda pair:pair[1])
        seeds=[p for p,_ in refined]
    for k in ("one","four"):
        assert results[k+"02"][1]<=results[k+"2"][1]+1e-10
    return results,seeds


def replay(seed,prior,sigma=0):
    env=SignalProbe(CFG)
    env.reset(seed=seed)
    seen=set()
    for j in range(120):
        theta=.35+j*.025
        env.step(.84*np.array([np.cos(theta),np.sin(theta)]))
        for i,h in enumerate(env.radio[sigma].history):
            if i in seen or len(h)!=4:
                continue
            seen.add(i)
            xy=np.array([(r.uav_x,r.uav_y) for r in h])
            pred,ends=search(xy,np.array([r.dbm for r in h]))
            truth=env._targets[i]
            row=dict(seed=seed,node=i,step=j+1)
            for k,(p,s) in pred.items():
                row[k]=float(np.linalg.norm(p-truth))
                row["score_"+k]=s
            ref=prior[seed,i]
            assert int(ref["step"])==j+1 and abs(float(ref["grid"])-row["one2"])<1e-6
            u=xy[-1]-xy[0]
            u/=np.linalg.norm(u)
            mirror=2*(xy[0]+u*((truth-xy[0])@u))-truth
            row["near_mirror"]=int(row["one2"]>100 and np.linalg.norm(pred["one2"][0]-mirror)<=50)
            row["min_candidate_error"]=float(min(np.linalg.norm(p-truth) for p in ends))
            yield row


def main():
    if not __debug__:
        raise ValueError("assertions required")
    with (PREV/"errors.csv").open(encoding="utf-8-sig") as f:
        prior={(int(r["seed"]),int(r["node"])):r for r in csv.DictReader(f) if r["sigma"]=="0"}
    rows=[r for seed in range(21000,21050) for r in replay(seed,prior)]
    assert len(rows)==234 and len(prior)==250
    used={(r["seed"],r["node"]) for r in rows}
    assert used=={k for k,v in prior.items() if v["grid"]!="NA"}
    result={}
    for k in METHODS:
        a=np.array([r[k] for r in rows])
        result[k]=dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),
            within=int((a<=100).sum()),rescued=sum(r["one2"]>100>=r[k] for r in rows),
            regressed=sum(r[k]>100>=r["one2"] for r in rows))
    result.update(mirrors=sum(r["near_mirror"] for r in rows),
                  any_candidate=sum(r["min_candidate_error"]<=100 for r in rows))
    for seed,i in sorted(set(prior)-used):
        rows.append(dict.fromkeys(rows[0],"NA")|dict(seed=seed,node=i))
    write_table(OUT/"paired.csv",rows)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    main()
