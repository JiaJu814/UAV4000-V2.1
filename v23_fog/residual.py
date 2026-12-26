"""Offline assisted diagnostics only. No signal estimates flow to a controller."""
from pathlib import Path
import csv
import json
import numpy as np
from .geometry import CFG, SIGMAS, SignalProbe, estimate, write_table, DOC as PREV

OUT=PREV.parent/'E04_residual'


def fit(xy, signal):
    lo=np.maximum(0.,(xy-600).max(axis=0))
    hi=np.minimum(4000.,(xy+600).min(axis=0))
    point=None
    for spacing in (20.,2.):
        if point is None:
            left,right=lo,hi
        else:
            left,right=np.maximum(lo,point-20),np.minimum(hi,point+20)
        axes=[np.arange(l,h+1.e-9,spacing) for l,h in zip(left,right)]
        if point is not None:
            axes=[np.unique(np.append(ax,v)) for ax,v in zip(axes,point)]
        grid=np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
        d2=np.square(grid[:,None,:]-xy).sum(2)
        ok=(d2<=600**2+1e-8).all(1)
        if not ok.any():
            return None
        residual=-40.-10.*np.log10(np.maximum(1.,d2[ok]))-signal
        point=grid[ok][np.square(residual).sum(1).argmin()]
    return point


def replay(seed,ref):
    env=SignalProbe(CFG)
    env.reset(seed=seed)
    seen=set()
    for j in range(120):
        theta=.35+j*.025
        env.step(.84*np.array([np.cos(theta),np.sin(theta)]))
        for i,h in enumerate(env.radio[0].history):
            if i in seen or len(h)<4:
                continue
            seen.add(i)
            prior=ref[seed,i]
            assert int(prior['step'])==j+1
            xy=np.array([(r.uav_x,r.uav_y) for r in h])
            for s in SIGMAS:
                rx=np.array([r.dbm for r in env.radio[s].history[i]])
                p,_=estimate(xy,rx)
                g=fit(xy,rx)
                target=env._targets[i]
                def err(q):
                    return float(np.linalg.norm(q-target))
                assert abs(err(p)-float(prior[f'error_{s}']))<1.e-6
                yield dict(seed=seed,node=i,step=j+1,sigma=s,centroid=err(xy.mean(0)),
                           linear=err(p),clipped=err(p.clip(0,4000)),grid=err(g) if g is not None else 'NA')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("assertions required")
    with (PREV/'nodes.csv').open(encoding='utf-8-sig') as f:
        ref={(int(r['seed']),int(r['node'])):r for r in csv.DictReader(f)}
    rows=[r for seed in range(21000,21050) for r in replay(seed,ref)]
    complete={(seed,i) for (seed,i),r in ref.items() if r['step']!='NA'}
    summary=[]
    for sigma in SIGMAS:
        block=[r for r in rows if r['sigma']==sigma]
        assert len(block)==234 and {(r['seed'],r['node']) for r in block}==complete
        for k in ('centroid','linear','clipped','grid'):
            valid=[r for r in block if r[k]!='NA']
            a=np.array([r[k] for r in valid])
            delta=a-np.array([r['centroid'] for r in valid])
            summary.append(dict(sigma=sigma,method=k,n=len(a),missing=250-len(a),
                    median_m=float(np.median(a)),p95_m=float(np.percentile(a,95)),
                    within100=int((a<=100).sum()),win=int((delta<0).sum()),
                    tie=int((delta==0).sum()),loss=int((delta>0).sum())))
        print(summary[-1])
    for seed,i in sorted(set(ref)-complete):
        for s in SIGMAS:
            rows.append(dict(seed=seed,node=i,step='NA',sigma=s,centroid='NA',linear='NA',clipped='NA',grid='NA'))
    write_table(OUT/'errors.csv',rows)
    write_table(OUT/'summary.csv',summary)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
