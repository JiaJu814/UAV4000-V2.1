import unittest
import torch
import numpy as np
from .public import PublicEnv
from .encoder import Encoder,pack


class Inputs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model=Encoder()
        self.env=PublicEnv()
        self.f=self.env.reset(seed=21000)

    def test_padding(self):
        batch=pack([self.f])
        self.assertEqual(self.model.pool(batch.nodes).count_nonzero(),0)
        self.f.radio[:,:,:4]=17
        self.assertTrue(torch.equal(self.model(batch),self.model(pack([self.f]))))

    def test_invalid(self):
        with self.assertRaises(TypeError):
            pack([tuple(self.f)])
        self.f.radio[0,0,4]=1
        with self.assertRaises(ValueError):
            pack([self.f])
        self.f.radio[0,0,4]=np.nan
        with self.assertRaises(ValueError):
            pack([self.f])

    def test_grad(self):
        for _ in range(120):
            f=self.env.step([.6,.6])[0]
        self.model(pack([f])).sum().backward()
        for layer in (self.model.shared,self.model.grid):
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in layer.parameters()))
            self.assertGreater(layer[0].weight.grad.abs().sum(),0)

    def test_equal_public(self):
        out=[]
        for xy in ([100.,300.],[300.,100.]):
            self.env.reset(seed=21000)
            e=self.env._plant
            e._targets=np.tile([3500.,3500.],(20,1))
            e._targets[0]=xy
            f=self.env.step([0.,0.])[0]
            out.append(self.model(pack([f])))
        self.assertTrue(torch.equal(*out))
