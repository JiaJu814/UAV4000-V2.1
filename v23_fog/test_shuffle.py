"""Shuffled conditional likelihood and PPO gradient verification, no optimizer."""
from pathlib import Path
import unittest
import torch
from .ablation import save
from .conditional import conditional
from .context import Context,distribution
from .encoder import Batch
from .policy import Policy,log_prob
from .test_context import frames


def objective(p,old,adv):
    ratio=(p-old).exp()
    return -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()


def gradient(y,model):
    return torch.cat([g.flatten() for g in torch.autograd.grad(y,model.parameters(),
                      allow_unused=True) if g is not None])


def audit(rho,changed):
    torch.manual_seed(42)
    model=Policy()
    c=Context(rho,42)
    data=list(frames())
    samples=[c.sample(model,x,r) for x,r in data]
    z=torch.stack([s[1] for s in samples])
    old=torch.stack([s[2] for s in samples])[5:].flatten()
    resets=torch.stack([r for x,r in data])
    if changed:
        with torch.no_grad():
            model.mean.bias.add_(.15)
            model.log_std.sub_(.09)
    out=[model(x) for x,r in data]
    mu=torch.stack([o[0] for o in out])
    ls=torch.stack([o[1] for o in out])
    ref=torch.stack([conditional(mu[:,i],ls,z[:,i],resets[:,i],rho)
                     for i in range(2)],1)[5:].flatten()
    g=torch.Generator().manual_seed(42)
    order=torch.randperm(14,generator=g)
    adv=torch.randn(14,generator=g)
    obj=objective(ref,old,adv)
    grad=gradient(obj,model)
    x=Batch(*(torch.cat(col) for col in zip(*(x for x,r in data))))
    latent=z.flatten(0,1)
    def evaluate(ids,prev):
        batch=Batch(*(v[ids] for v in x))
        prior=Batch(*(v[prev] for v in x)),latent[prev]
        m,s,_=distribution(model,batch,prior,resets.flatten()[ids],rho)
        return log_prob(m,s,latent[ids])
    probs=[]
    loss=0.
    for part in order.split(4):
        p=evaluate(part+10,part+8)
        probs.append(p)
        loss=loss+objective(p,old[part],adv[part])*len(part)/len(order)
    actual=torch.cat(probs)[order.argsort()]
    metric=dict(lp=float((ref-actual).abs().max().detach()),
                objective=float((obj-loss).abs().detach()),
                gradient=float((grad-gradient(loss,model)).abs().max()))
    if not changed:
        metric["lp"]=max(metric["lp"],float((actual-old).abs().max().detach()))
    if not all(v<=1e-4 for v in metric.values()):
        raise ValueError(metric)
    with torch.no_grad():
        wrong=evaluate(order+10,order.roll(1)+10)
        gap=float((wrong-ref[order]).abs().max())
        if not (gap>1e-4 if rho else gap<=1e-4):
            raise ValueError("negative control")
    return dict(seed=42,rho=rho,changed=int(changed),wrong=gap,**metric)


class ShuffleTests(unittest.TestCase):
    def test_order(self):
        for rho in (0.,.85):
            for change in (False,True):
                self.assertLessEqual(audit(rho,change)["gradient"],1e-4)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[audit(r,c) for r in (0.,.85) for c in (False,True)]
    print(rows)
    save(Path("experiments/V2.3/E33_shuffle"),rows)
