import unittest
import torch
from .edge_head import proximity,EdgePolicy,EdgeUpdate
from .ar_update import ARPolicy
from .encoder import Batch
from .test_update import equal


class TestEdge(unittest.TestCase):
    def test_geometry(self):
        xy=torch.tensor([[0.,0.],[1.,1.],[.5,.5],[.075,.925]])
        expected=torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,1.],[0.,0.,0.,0.],[.5,0.,0.,.5]])
        torch.testing.assert_close(proximity(xy),expected,rtol=0,atol=1e-6)

    def test_identity_and_gradient(self):
        torch.manual_seed(42)
        ref=ARPolicy()
        torch.manual_seed(42)
        m=EdgePolicy()
        x=Batch(torch.zeros(2,11),torch.zeros(2,20,22),torch.zeros(2,40,40,dtype=torch.uint8))
        x.own[1,:2]=1.
        assert equal(ref.act(x),m.act(x))
        m(x)[0].sum().backward()
        torch.testing.assert_close(m.edge.grad,torch.ones(2,4))
        with torch.no_grad():
            m.edge.fill_(1.)
        assert torch.equal(ref(x)[2],m(x)[2])
        x.own[:,:2]=.5
        assert equal(ref.act(x),m.act(x))

    def test_reject_old(self):
        with self.assertRaises(ValueError):
            EdgeUpdate.restore(dict(schema="D04/ar-update/1"),rho=0.)

