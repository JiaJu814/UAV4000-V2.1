from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from v22_fog import replay_checkpoint as cp
from .context import Context,distribution
from .conditional import conditional
from .encoder import Batch
from .policy import Policy
from .ablation import save


def frames():
    g=torch.Generator().manual_seed(42)
    for t in range(12):
        x=Batch(torch.rand(2,11,generator=g),torch.rand(2,20,22,generator=g),
                torch.randint(101,(2,40,40),generator=g,dtype=torch.uint8))
        yield x,torch.tensor([t in (0,6),t in (0,8)])


@torch.no_grad()
def audit(rho):
    torch.manual_seed(42)
    a=Policy().eval()
    c=Context(rho,42)
    job=dict(schema="D04/synthetic/1",rho=rho,lanes=2,cut=5)
    peak=torch.zeros(2)
    for t,(x,reset) in enumerate(frames()):
        if t==7:
            for model in (a,b):
                model.mean.bias.add_(.15)
                model.log_std.sub_(.09)
        prev=c.previous
        result=c.sample(a,x,reset)
        mu,ls,_=a(x)
        if prev is not None:
            m,s,_=a(prev[0])
        for i in range(2):
            history=None if prev is None else (m[i],s,prev[1][i])
            lp=conditional(mu[i:i+1],ls[None],result[1][i:i+1],reset[i:i+1],rho,history)
            peak[i]=max(peak[i],abs(lp[0]-result[2][i]))
        if t==4:
            with TemporaryDirectory() as tmp:
                cp.save(tmp,job,dict(weights=a.state_dict(),context=c.snapshot()))
                data,_=cp.restore(tmp,job)
            b=Policy().eval()
            b.load_state_dict(data["weights"])
            d=Context(rho,999)
            d.restore(data["context"],2)
        elif t>4:
            other=d.sample(b,x,reset)
            if not all(torch.equal(i,j) for i,j in zip(result,other)) or not torch.equal(
                    c.rng.get_state(),d.rng.get_state()):
                raise ValueError("replay mismatch")
    if not (peak<=1e-6).all():
        raise ValueError("likelihood mismatch")
    return [dict(seed=42,rho=rho,lane=i,matched=7,peak=float(peak[i])) for i in range(2)]


class ContextTests(unittest.TestCase):
    def test_replay(self):
        for rho in (0.,.85):
            self.assertEqual(len(audit(rho)),2)

    def test_isolation(self):
        m=Policy()
        c=Context(.85,42)
        x,_=next(frames())
        reset=torch.tensor([True,False])
        with self.assertRaises(ValueError):
            distribution(m,x,None,reset,.85)
        c.sample(m,x,torch.ones_like(reset))
        with self.assertRaises(ValueError):
            Context(0.,42).restore(c.snapshot(),2)
        before=distribution(m,x,c.previous,reset,.85)[0]
        c.previous[1][0]+=100
        after=distribution(m,x,c.previous,reset,.85)[0]
        self.assertTrue(torch.equal(before,after))
        c.previous[1][1]+=1
        self.assertFalse(torch.equal(after,distribution(m,x,c.previous,reset,.85)[0]))


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=audit(0.)+audit(.85)
    print(rows)
    save(Path("experiments/V2.3/E31_context"),rows)
