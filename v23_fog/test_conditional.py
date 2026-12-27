"""Independent multivariate reference for D04 correlated policy likelihood."""
from pathlib import Path
import unittest
import torch
from .conditional import conditional
from .policy import log_prob
from .check_signal import write_table


def reference(mu,ls,z,reset,rho):
    t=torch.arange(len(z))
    ep=reset.long().cumsum(0)
    corr=(rho**(t[:,None]-t).abs().double())*(ep[:,None]==ep)
    scale=ls.T.exp()
    cov=scale[:,:,None]*corr*scale[:,None,:]
    d=torch.distributions.MultivariateNormal(mu.T,covariance_matrix=cov)
    return d.log_prob(z.T).sum()-torch.log1p(-z.tanh().square()).sum()


def audit():
    g=torch.Generator().manual_seed(42)
    def sample():
        return torch.randn((8,2),generator=g,dtype=torch.double)
    old=sample()*.2
    std=sample()*.1-.8
    mu=(old+.15*sample()).requires_grad_()
    ls=(std+.09*sample()).requires_grad_()
    z=old+std.exp()*sample()
    reset=torch.tensor([True,False,False,False,False,True,False,False])
    rows=[]
    for rho in (0.,.85):
        def evaluate(m,s):
            return conditional(m,s,z,reset,rho)
        def split(m,s):
            return torch.cat((conditional(m[:3],s[:3],z[:3],reset[:3],rho),
                              conditional(m[3:],s[3:],z[3:],reset[3:],rho,(m[2],s[2],z[2]))))
        p=evaluate(mu,ls)
        q=reference(mu,ls,z,reset,rho)
        r=split(mu,ls)
        def gradient(y):
            return torch.cat(torch.autograd.grad(y.sum(),(mu,ls),retain_graph=True))
        errors=dict(joint=(p.sum()-q).abs(),old=(evaluate(old,std).sum()-reference(old,std,z,reset,rho)).abs(),
                    split=(p-r).abs().max(),gradient=(gradient(p)-gradient(q)).abs().max(),
                    split_grad=(gradient(p)-gradient(r)).abs().max())
        if not rho:
            errors["joint"]=torch.maximum(errors["joint"],(p-log_prob(mu,ls,z)).abs().max())
        if not all(float(x.detach())<=1e-8 for x in errors.values()):
            raise ValueError(errors)
        stale=conditional(mu[3:],ls[3:],z[3:],reset[3:],rho,(old[2],std[2],z[2]))
        gap=float((stale[0]-p[3]).detach().abs())
        if rho and gap<=1e-8:
            raise ValueError("counterexample missing")
        rows.append(dict(seed=42,rho=rho,stale_error=gap,**{k:float(v.detach()) for k,v in errors.items()}))
    return rows


class Likelihood(unittest.TestCase):
    def test_joint(self):
        self.assertEqual(len(audit()),2)

    def test_missing(self):
        z=torch.zeros(2,2)
        with self.assertRaises(ValueError):
            conditional(z,z,z,torch.zeros(2,dtype=torch.bool),.85)


if __name__=="__main__":
    rows=audit()
    print(rows)
    write_table(Path("experiments/V2.3/E30_likelihood/pairs.csv"),rows)
