import unittest
from .norm_head import NormPolicy, NormUpdate, ZeroPolicy, ZeroUpdate, torch


class TestNorm(unittest.TestCase):
    def test_normalization(self):
        torch.manual_seed(42)
        a=ZeroPolicy()
        torch.manual_seed(42)
        b=NormPolicy()
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
        for k,v in a.state_dict().items():
            self.assertTrue(torch.equal(v,b.state_dict()[k]))
        x=torch.randn(8,128)
        layer=b.trunk[2]
        expected=(x-x.mean(1,keepdim=True))/(x.var(1,unbiased=False,keepdim=True)+1e-5).sqrt()
        torch.testing.assert_close(layer(x),expected)
        torch.testing.assert_close(layer(x)[:1],layer(x[:1]))
        self.assertFalse(layer(torch.ones_like(x)).any())

    def test_isolation(self):
        for a,b in ((ZeroUpdate,NormUpdate),(NormUpdate,ZeroUpdate)):
            with self.assertRaises(ValueError):
                b.restore(dict(schema=a.schema),rho=0.)
            with self.assertRaises(RuntimeError):
                b.policy_cls().load_state_dict(a.policy_cls().state_dict())
