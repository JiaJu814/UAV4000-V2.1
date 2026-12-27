"""D04 linear decomposition using a shared advantage scale, no update."""
from pathlib import Path
from unittest.mock import patch
import torch
from v22_fog.config import REWARDS as R
from v22_fog.networks import weight_hash
from .ablation import actor,save
from .gradient import training,contact,grad,losses
from .feedback import public_reward
from .encoder import Batch
from .update import gae

DOC=Path("experiments/V2.3/E24_credit")


def components():
    events=[]
    def capture(**kw):
        t=public_reward(**kw)
        scale=R.eval_scale
        row=dict(service=R.rx_per_s*kw["dt_rx_s"],collect=scale*R.collect*kw["k_done"],
                 discovery=t["discovery_bonus"],coverage=t["coverage_bonus"],
                 energy=-scale*R.energy*kw["step_energy_j"],time=R.step,
                 wall=scale*R.wall*float(kw["hit_wall"]),terminal=scale*kw["terminal"])
        if not abs(sum(row.values())-t["r_train"])<=1e-6:
            raise ValueError("reward mismatch")
        events.append(row)
        return t
    recorded=[]
    def original_gae(r,v,t,h):
        result=gae(r,v,t,h)
        recorded.append((v[-1].clone(),result[0].clone()))
        return result
    with patch("v23_fog.public.public_reward",capture), patch("v23_fog.gradient.gae",original_gae):
        l=training()
    _,_,_,_,_,v,r,t,h=map(torch.stack,zip(*l.pending))
    if len(events)!=2000 or t.any() or h.any():
        raise ValueError("rollout structure")
    parts={k:torch.tensor([row[k] for row in events],device="cuda",dtype=r.dtype).view_as(r)
           for k in events[0]}
    torch.testing.assert_close(sum(parts.values()),r,rtol=0,atol=1e-6)
    return l,parts,*recorded[0]


def split(l,parts,last_value,raw):
    _,_,_,_,_,v,r,t,h=map(torch.stack,zip(*l.pending))
    last=.99*last_value
    diff=-v.clone()
    diff[:-1]+=.99*v[1:]
    boot=torch.zeros_like(v)
    boot[-1]=last
    zeros=torch.zeros((len(r)+1,r.size(1)),device=r.device)
    denom=raw.flatten().std(unbiased=False)+1e-8
    result={}
    for name,x in dict(**parts,interior=diff,bootstrap=boot).items():
        adv=gae(x,zeros,t,h)[0].flatten()
        result[name]=(adv-adv.mean())/denom
    torch.testing.assert_close(sum(result.values()),l.u.data[-2],rtol=0,atol=1e-4)
    return result


def run():
    final,dev=actor()
    l,parts,last,raw=components()
    model=l.actor
    initial=weight_hash(model)
    pieces=split(l,parts,last,raw)
    x,axis=contact(final,dev)
    normal=model(x)[0].tanh().gather(1,axis[:,None]).mean()
    q=grad(normal,model)
    a,b,c,z,p,_,_=l.u.data
    ratio=(model.evaluate(Batch(a,b,c),z)[0]-p).exp()
    if (ratio-1).abs().max()>.0001:
        raise ValueError("inactive clip required")
    gradients={k:grad(-(ratio*adv).mean(),model) for k,adv in pieces.items()}
    ref=grad(losses(l,slice(None))["policy"],model)
    torch.testing.assert_close(sum(gradients.values()),ref,atol=1e-4,rtol=0)
    if weight_hash(model)!=initial:
        raise ValueError("parameters changed")
    rows=[]
    for name,g in gradients.items():
        rows.append(dict(seed=42,component=name,adv_std=float(pieces[name].std(unbiased=False)),
                         norm=float(g.norm()),normal=-float(q@g)))
    save(DOC,rows)
    print("gradient error",float((ref-sum(gradients.values())).abs().max()))
    print("total",-float(q@ref),sum(r["normal"] for r in rows))
    print({r["component"]:r["normal"] for r in rows})


if __name__=="__main__":
    run()
