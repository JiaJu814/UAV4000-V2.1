"""No model calls. Compare encodings on recorded diagnostic and development values."""
import json
import numpy as np
from .e06 import BASE,DOC
from .e06_review import write_table

OUT=DOC.parent/'E09_bounded'


def transform(x,kind):
    if kind=='raw':
        z=x
    elif kind=='fixed':
        z=x/(x+.02)
    elif kind=='relative':
        z=x/(x.max(1,keepdims=True)+.005)
    else:
        raise ValueError(kind)
    assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
    assert np.array_equal(z==0,x==0)
    assert np.array_equal(np.sign(z[:,:,None]-z[:,None,:]),np.sign(x[:,:,None]-x[:,None,:]))
    return z


def screen():
    data=json.loads((DOC/'calibration.json').read_bytes())['rows']
    assert [(r['seed'],r['heading']) for r in data]==[(m,h) for m in range(21000,21050) for h in range(8)]
    pred,actual=[np.array([r[k] for r in data]).reshape(-1,8) for k in ['score','actual']]
    dev=json.loads((BASE/'DE_pilot/logs/DE-42/dev.json').read_bytes())[0]
    assert dev['steps']==40000 and [r['map_seed'] for r in dev['rows']]==list(range(23000,23050))
    obs=[(j,d[-8:]) for r in dev['rows'] for j,d in enumerate(r['decisions']) if d[3]=='explore']
    t=np.array([j for j,x in obs])
    x=np.array([x for j,x in obs],float)
    assert len(x)==28708
    rows=[]
    for tag in ('raw','fixed','relative'):
        transform(np.zeros((1,8)),tag)
        err=abs(transform(pred,tag)-transform(actual,tag))
        z=transform(x,tag)
        for label,mask in [('early',t<120),('mid',(t>=120)&(t<480)),('late',t>=480)]:
            s=np.ptp(z[mask],axis=1)
            rows.append(dict(method=tag,block=label,n=len(s),spread=s.mean(),
                             median=np.median(s),zero=np.mean(s==0),
                             above_raw=np.mean(z[mask].max(1)>x.max()),
                             mae=err.mean(),p95=np.percentile(err,95),worst=err.max(),
                             ratio=s.mean()/np.percentile(err,95)))
    return rows


if __name__=='__main__':
    result=screen()
    write_table(OUT/'encoding.csv',result)
    for r in result[2::3]:
        print(r['method'],r['n'],*(round(r[k],6) for k in
              ('spread','median','zero','above_raw','mae','p95','worst','ratio')))
