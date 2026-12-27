from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from v22_fog import replay_checkpoint as cp
from .ar_update import ARUpdate
from .context import Context
from .encoder import Batch
from .test_context import frames
from .test_update import equal
from .ablation import save


def start(rho):
    torch.manual_seed(42)
    u=ARUpdate(42,rho)
    ctx=Context(rho,42)
    data=[]
    for x,reset in frames():
        prior=ctx.previous or (x,torch.zeros(2,2))
        _,z,lp,v=ctx.sample(u.model,x,reset)
        data.append((*x,*prior[0],prior[1],reset,z,lp,v))
    a,b,c,d,e,f,prev,reset,z,p,v=map(torch.cat,zip(*data))
    adv=torch.linspace(-1,1,24)
    u.begin_roll(Batch(a,b,c),(Batch(d,e,f),prev),reset,z,p,adv,v+adv,4,2)
    return u,ctx


def audit(rho):
    u,c=start(rho)
    u.step()
    if not u.model.history.weight.grad.abs().sum()>0:
        raise ValueError("no history gradient")
    with TemporaryDirectory() as folder:
        job=dict(schema="D04/update-test/1",rho=rho,seed=42)
        cp.save(folder,job,dict(update=u.snapshot(),context=c.snapshot()))
        packet,_=cp.restore(folder,job)
    b=ARUpdate.restore(packet["update"],rho=rho)
    other=Context(rho,999)
    other.restore(packet["context"],2)
    rows=[]
    while u.cursor<len(u.order):
        ref=u.step()
        got=b.step()
        if ref!=got or not equal(u.snapshot(),b.snapshot()):
            raise ValueError("update divergence")
        rows.append(dict(seed=42,rho=rho,step=u.cursor,loss=ref[0],norm=ref[1],matched=1))
    x,reset=list(frames())[1]
    if not equal(c.sample(u.model,x,reset),other.sample(b.model,x,reset)):
        raise ValueError("generator divergence")
    return rows


class ARTests(unittest.TestCase):
    def test_update(self):
        for rho in (0.,.85):
            self.assertEqual(len(audit(rho)),11)

    def test_initial_and_mask(self):
        u,_=start(.85)
        m=u.model
        z=torch.tensor([[1.,2.],[1.,2.]])
        reset=torch.tensor([True,False])
        v=torch.tensor([3.,3.])
        self.assertTrue(torch.equal(m.value_with_history(v,z,reset),v))
        with torch.no_grad():
            m.history.weight.fill_(1.)
        self.assertEqual(m.value_with_history(v,z,reset).tolist(),[3.,7.])

    def test_bad_state(self):
        u,_=start(.85)
        with self.assertRaises(ValueError):
            ARUpdate.restore(u.snapshot(),rho=0.)
        with self.assertRaises(ValueError):
            ARUpdate.restore(dict(u.snapshot(),cursor=-1),rho=.85)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=audit(0.)+audit(.85)
    print(len(rows),rows[10],rows[-1])
    save(Path("experiments/V2.3/E34_update"),rows)
