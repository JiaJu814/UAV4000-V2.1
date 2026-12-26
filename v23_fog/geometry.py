"""D04 offline location diagnostic. Only the scorer accesses the hidden targets."""
from pathlib import Path
import json
import numpy as np
from v22_fog.e06_review import write_table
from .signal import SignalProbe,SIGMAS
from .check_signal import CFG

DOC=Path(__file__).resolve().parents[1]/"experiments/V2.3/E03_geometry"


def estimate(xy, signal):
    xy=np.asarray(xy,dtype=np.float64)
    radii=10.**((-40.-np.asarray(signal,dtype=np.float64))/20.)
    if xy.shape!=(4,2) or radii.shape!=(4,) or not np.isfinite(radii).all():
        raise ValueError("four complete readings required")
    q=xy-xy[0]
    design=2*q[1:]
    rhs=(q[1:]**2).sum(1)+radii[0]**2-radii[1:]**2
    delta,_,rank,s=np.linalg.lstsq(design,rhs,rcond=None)
    return (xy[0]+delta,float(s[0]/s[-1])) if rank==2 else (None,None)


def controls():
    assert estimate([[0.,0.],[1.,0.],[2.,0.],[3.,0.]],[-50.]*4)==(None,None)
    target=np.array([14.,-5.])
    xy=np.array([[0.,0.],[5.,0.],[0.,3.],[2.,4.]])
    signals=-40.-20.*np.log10(np.linalg.norm(xy-target,axis=1))
    np.testing.assert_allclose(estimate(xy,signals)[0],target,atol=1e-8)


def audit(seed):
    env=SignalProbe(CFG)
    env.reset(seed=seed)
    seen=set()
    rows=[]
    for j in range(120):
        theta=.35+j*.025
        env.step(.84*np.array([np.cos(theta),np.sin(theta)]))
        for i,history in enumerate(env.radio[0].history):
            if len(history)!=4 or i in seen:
                continue
            seen.add(i)
            xy=np.array([(h.uav_x,h.uav_y) for h in history])
            row=dict(seed=seed,node=i,step=j+1)
            predictions={}
            for sigma in SIGMAS:
                measurements=[r.dbm for r in env.radio[sigma].history[i]]
                predictions[sigma],cond=estimate(xy,measurements)
            target=env._targets[i]
            row.update(condition=cond if cond is not None else 'NA',
                       centroid=float(np.linalg.norm(xy.mean(0)-target)))
            for s,p in predictions.items():
                row[f'error_{s}']=float(np.linalg.norm(p-target)) if p is not None else 'NA'
                row[f'outside_{s}']=int(((p<0)|(p>4000)).any()) if p is not None else 'NA'
            rows.append(row)
    for i in set(np.flatnonzero(env.discovered))-seen:
        rows.append(dict(seed=seed,node=int(i),step='NA',condition='NA',centroid='NA',
                         **{f'{tag}_{s}':'NA' for s in SIGMAS for tag in ('error','outside')}))
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("assertions required")
    controls()
    rows=[r for m in range(21000,21050) for r in audit(m)]
    assert len(rows)==250 and sum(r['step']!='NA' for r in rows)==234
    output={}
    for k in ('condition','centroid','error_0','error_2','error_5'):
        a=np.array([r[k] for r in rows if r[k]!='NA'])
        output[k]=dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max()))
        if k!='condition':
            output[k]['within100']=int((a<=100).sum())
        if k.startswith('error'):
            output[k]['outside']=sum(r['outside_'+k[-1]] for r in rows if r[k]!='NA')
    print(output)
    write_table(DOC/'nodes.csv',rows)
    (DOC/'summary.json').write_text(json.dumps(output,indent=2),encoding='utf8')
