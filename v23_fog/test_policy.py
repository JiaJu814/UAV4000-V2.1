import unittest
import torch
from .encoder import pack
from .public import PublicEnv
from .policy import Policy,log_prob


class PolicyTests(unittest.TestCase):
    def test_jacobian(self):
        z=torch.tensor([[.21,-1.7]],dtype=torch.float64)
        mu=z*.2
        ls=z*.1
        d=torch.distributions.Normal(mu,ls.exp())
        expected=(d.log_prob(z)-(1-z.tanh().square()).log()).sum(-1)
        torch.testing.assert_close(log_prob(mu,ls,z),expected)
        self.assertTrue(torch.isfinite(log_prob(mu,ls,z*100)).all())

    def test_eval(self):
        x=pack([PublicEnv().reset(seed=21000)])
        m=Policy()
        g=torch.Generator().manual_seed(42)
        before=g.get_state()
        global_before=torch.get_rng_state()
        a=m.act(x)[0]
        self.assertTrue(torch.equal(a,m(x)[0].tanh()))
        self.assertTrue(torch.equal(before,g.get_state()))
        self.assertTrue(torch.equal(global_before,torch.get_rng_state()))
        u,z,p,v=m.act(x,generator=g)
        self.assertFalse(torch.equal(before,g.get_state()))
        self.assertTrue(torch.equal(u,z.tanh()))
        self.assertTrue(torch.equal(p,m.evaluate(x,z)[0]))
