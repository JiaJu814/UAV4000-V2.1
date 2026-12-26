"""Exploratory only. Stratify existing flights by time; no training or policy calls."""
import json
import numpy as np
from .e06 import ARMS, BASE, DOC
from .e06_review import write_table


def windows(row):
    p=np.array(row['path_m'])
    a=row['decisions']
    assert len(p)==len(a)+1
    assert sum(d[4] for d in a)==round(row['coverage']*160000)
    assert sum(d[5] for d in a)==row['found_nodes']
    assert abs(sum(d[6] for d in a)-row['rx_s'])<1e-5
    for i in range(0,len(a),120):
        block=a[i:i+120]
        q=p[i:i+len(block)+1]
        dist=np.linalg.norm(np.diff(q,axis=0),axis=1).sum()
        # Distance from the nearest path point at least 60 decisions earlier.
        revisits=[np.square(p[:j-59]-p[j]).sum(1).min()<=100**2
                  for j in range(max(60,i+1),i+len(block)+1)]
        vec=np.asarray([d[:2] for d in block])
        scores=np.asarray([d[-8:] for d in block])
        spread=np.ptp(scores,axis=1)
        angle=np.floor(np.arctan2(vec[:,1],vec[:,0])*4/np.pi+.5).astype(int)%8
        chosen=scores[np.arange(len(block)),angle]
        mask=(spread>1e-7)&(np.linalg.norm(vec,axis=1)>1e-6)&np.array([d[3]=='explore' for d in block])
        top=(chosen>=scores.max(1)-1e-7)&mask
        yield dict(start=i+1,n=len(block),distance_m=dist,net_m=np.linalg.norm(q[-1]-q[0]),
                   gain_pp=sum(d[4] for d in block)/1600.,new=sum(d[5] for d in block),
                   rx_s=sum(d[6] for d in block),queries=sum(d[7] for d in block),
                   explore=sum(d[3]=='explore' for d in block),revisit_n=len(revisits),
                   revisit=sum(revisits),direction_n=mask.sum(),top=top.sum(),
                   still=int(dist<1),no_gain=int(not any(d[4] for d in block)),
                   no_new=int(not any(d[5] for d in block)))


def investigate(arms=ARMS):
    raw=[]; summary=[]
    for arm in arms:
        path=BASE/(arm+'_pilot')/'logs'/(arm+'-42')/'dev.json'
        for rec in json.loads(path.read_bytes()):
            by_start={}
            for row in rec['rows']:
                for w in windows(row):
                    raw.append(dict(arm=arm,step=rec['steps'],map_seed=row['map_seed'],**w))
                    by_start.setdefault(w['start'],[]).append(w)
            for start,rows in by_start.items():
                def total(k):
                    return sum(z[k] for z in rows)
                def rate(k,d):
                    return total(k)/total(d) if total(d) else 'NA'
                summary.append(dict(arm=arm,step=rec['steps'],start=start,maps=len(rows),
                    **{k:round(total(k)/len(rows),5) for k in ['distance_m','net_m','gain_pp','new','rx_s','queries','explore']},
                    **{k:total(k) for k in ['no_gain','no_new','still']},
                    revisits=rate('revisit','revisit_n'),top_fraction=rate('top','direction_n')))
    return raw,summary


if __name__=='__main__':
    raw,summary=investigate()
    write_table(DOC/'pilot42'/'windows.csv',summary)
    write_table(BASE/'windows_maps.csv',raw)
