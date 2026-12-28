import unittest
from .clock_head import ClockPolicy, ClockUpdate, NormUpdate, torch
from .encoder import Batch


class ClockTests(unittest.TestCase):
    def test_actor_only(self):
        torch.manual_seed(42)
        m=ClockPolicy()
        with torch.no_grad():
            m.mean.weight.normal_()
            m.far.weight.normal_()
        own=torch.rand(8,11,requires_grad=True)
        original=own.detach().clone()
        x=Batch(own,torch.rand(8,20,22),torch.zeros(8,40,40,dtype=torch.uint8))
        y=own.detach().clone()
        y[:,5]=1-y[:,5]
        a,_,v=m(x)
        b,_,w=m(x._replace(own=y))
        self.assertTrue(torch.equal(own,original) and torch.equal(a,b))
        self.assertFalse(torch.equal(v,w))
        self.assertFalse(torch.autograd.grad(a.sum(),own)[0][:,5].any())
        self.assertTrue(torch.autograd.grad(v.sum(),own)[0][:,5].any())

    def test_isolation(self):
        for a,b in ((ClockUpdate,NormUpdate),(NormUpdate,ClockUpdate)):
            with self.assertRaises(ValueError):
                b.restore(dict(schema=a.schema),rho=0.)
            with self.assertRaises(RuntimeError):
                b.policy_cls().load_state_dict(a.policy_cls().state_dict())
