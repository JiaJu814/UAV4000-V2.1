"""Frozen 40k actor, offline scale probes. No new rollouts with changed actions."""
import csv
import json
import torch
from .e07_response import samples,velocity,OUT as PRIOR
from .e06 import ARMS,BASE,DOC
from .e06_review import write_table

OUT=DOC.parent/'E08_scale'


@torch.no_grad()
def analyze(arm):
    source=BASE/(arm+'_pilot')/'logs'/(arm+'-42')/'dev.json'
    ref=json.loads(source.read_bytes())[0]
    assert ref['steps']==40000 and [r['map_seed'] for r in ref['rows'][:5]]==list(range(23000,23005))
    model,x,c,a,index,err,diff=samples(arm,ref)
    scores=x[:,91:]
    W=model.encoder.mlp[0].weight[:,91:]
    contrast=W-W.mean(1,keepdim=True)
    m=scores.mean(1,keepdim=True)
    strength=((scores-m)@W.T).norm(dim=1)
    lo,hi=scores.min(),scores.max()
    def run(s):
        y=x.clone()
        y[:,91:]=s
        return velocity(model(y,c))
    eye=torch.eye(8)-1/8
    slopes=[]
    for delta in eye/eye.norm(dim=1,keepdim=True):
        plus=run(scores+1e-4*delta)
        minus=run(scores-1e-4*delta)
        slopes.append((plus-minus).norm(dim=1)/2e-4)
    slope=torch.stack(slopes).square().mean(0).sqrt()
    blocks={'early':torch.tensor([j<=120 for _,j in index]),
            'mid':torch.tensor([120<j<=480 for _,j in index]),
            'late':torch.tensor([480<j for _,j in index])}
    with (PRIOR/'response.csv').open(encoding='utf-8-sig') as f:
        baseline={r['block']:float(r['delta']) for r in csv.DictReader(f)
                  if r['arm']==arm and r['step']=='40000' and r['change']=='opposite'}
    result=[]
    for g in ([1,5,10,25] if arm=='DE' else [1]):
        u=scores if g==1 else m+g*(scores-m)
        out=((u<0)|(u>1)).any(1).float()
        uncommon=((u<lo)|(u>hi)).any(1).float()
        for clip in ([False,True] if g!=1 else [False]):
            z=u.clamp(0,1) if clip else u
            reverse=(run(z)-run(z.roll(4,1))).norm(dim=1)
            assert torch.isfinite(torch.stack([reverse,slope,strength])).all()
            if arm=='A':
                assert not any(t.count_nonzero() for t in (reverse,slope,W))
            for b,mask in blocks.items():
                def avg(t):
                    return float(t[mask].double().mean())
                if g==1:
                    assert abs(avg(reverse)-baseline[b])<1e-5
                result.append(dict(arm=arm,block=b,gain=g,clip=clip,n=int(mask.sum()),
                    preclip_invalid=avg(out),preclip_uncommon=avg(uncommon),
                    reversal=avg(reverse),mean_spread=avg(scores.amax(1)-scores.amin(1)),
                    W_norm=float(W.norm()),contrast_norm=float(contrast.norm()),
                    base_contribution=avg(strength),base_slope=avg(slope),
                    path_err=err,action_err=diff))
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    rows=[row for arm in ARMS for row in analyze(arm)]
    assert len(rows)==27
    write_table(OUT/'probes.csv',rows)
    for r in rows:
        if r['block']=='late':
            print(r['arm'],r['gain'],r['clip'],*(round(r[k],6) for k in
                ['preclip_invalid','preclip_uncommon','reversal','mean_spread','contrast_norm','base_contribution','base_slope']))
