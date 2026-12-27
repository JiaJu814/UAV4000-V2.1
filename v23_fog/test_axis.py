import unittest
import torch
from .axis_head import AxisPolicy,AxisUpdate
from .ar_update import ARPolicy
from .encoder import Batch
from .test_update import equal


class TestAxis(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.ref=ARPolicy()
        torch.manual_seed(42)
        self.m=AxisPolicy()
        self.x=Batch(torch.zeros(4,11),torch.zeros(4,20,22),torch.zeros(4,40,40,dtype=torch.uint8))
        self.x.own[:,:2]=torch.tensor([[0.,1.],[1.,0.],[.5,.5],[.25,.75]])

    def test_geometry(self):
        m,x=self.m,self.x
        assert equal(self.ref.act(x),m.act(x))
        with torch.no_grad():
            m.far.bias.add_(1.)
        torch.testing.assert_close(m(x)[0]-self.ref(x)[0],x.own[:,:2])
        assert torch.equal(self.ref(x)[2],m(x)[2])

    def test_gradient(self):
        m,x=self.m,self.x
        y=m(x)[0][:,1]
        params=[*m.mean.parameters(),*m.far.parameters()]
        grads=[torch.cat([g.flatten() for g in torch.autograd.grad(v,params,retain_graph=True)]) for v in y]
        assert grads[0].dot(grads[1])==0
        for g,q in zip(grads,x.own[:,1]):
            assert g[257]==1-q and g[-1]==q and g[256]==g[-2]==0

    def test_reject_old(self):
        for schema in ("D04/ar-update/1","D04/edge-update/1"):
            with self.assertRaises(ValueError):
                AxisUpdate.restore(dict(schema=schema),rho=0.)
