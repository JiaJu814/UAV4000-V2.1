import unittest
from .zero_head import ZeroPolicy, ZeroUpdate, AxisPolicy, torch
from .encoder import Batch


class TestZero(unittest.TestCase):
    def test_neutral(self):
        torch.manual_seed(42)
        ref=AxisPolicy()
        rng=torch.get_rng_state()
        torch.manual_seed(42)
        m=ZeroPolicy()
        assert torch.equal(torch.get_rng_state(),rng)
        for k,v in m.state_dict().items():
            if k.startswith(("mean.","far.")):
                assert not v.any()
            else:
                assert torch.equal(v,ref.state_dict()[k])
        x=Batch(torch.rand(5,11),torch.rand(5,20,22),torch.zeros(5,40,40,dtype=torch.uint8))
        assert not m.act(x)[0].any()
        assert m.act(x,generator=torch.Generator().manual_seed(42))[0].abs().sum()>0
        assert torch.equal(ref(x)[2],m(x)[2])
        m(x)[0].sum().backward()
        assert all(not p.grad.any() for p in m.trunk.parameters())
        assert m.mean.bias.grad.min()>0 and m.far.bias.grad.min()>0

    def test_schema(self):
        with self.assertRaises(ValueError):
            ZeroUpdate.restore(dict(schema="D04/axis-update/1"),rho=0.)
