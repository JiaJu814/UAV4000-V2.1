import unittest
import numpy as np
from .public import PublicEnv, Observation


class PublicBoundary(unittest.TestCase):
    def test_split_and_shape(self):
        with self.assertRaises(PermissionError):
            PublicEnv(split="test")
        e=PublicEnv()
        with self.assertRaises(PermissionError):
            e.reset(seed=26000)
        x=e.reset(seed=21000)
        self.assertEqual(x._fields,("own","radio","service","coverage"))
        self.assertEqual([a.shape for a in x],[(11,),(20,4,5),(20,2),(40,40)])
        x.own[:]=123
        x.coverage[:]=100
        self.assertEqual(e._plant.pos.sum(),0)
        self.assertEqual(e._plant.cov40.sum(),0)

    def test_public_equivalence(self):
        trajectories=[]
        for sign in (-1,1):
            e=PublicEnv()
            e.reset(seed=21000)
            plant=e._plant
            plant._targets=np.tile([3500.,3500.],(20,1))
            plant._targets[7]=[200.+sign*100.,200.-sign*100.]
            plant._required_s=np.full(20,3.)
            first=e.step(np.zeros(2))
            self.assertEqual(first[0].service[7,1],2.)
            # Same initial RSSI, different target direction and hidden demands.
            plant._required_s[0]=3.+sign
            second=e.step(np.array([1.,0.]))
            self.assertEqual(len(second),4)
            self.assertEqual(second[0].service[7,1],3.)
            trajectories.append((first,second))
        for x,y in zip(*trajectories):
            for a,b in zip(x[0],y[0]):
                np.testing.assert_array_equal(a,b)
            self.assertEqual(x[1:],y[1:])

    def test_reset_and_handshake(self):
        env=PublicEnv()
        env.reset(seed=21000)
        env._plant._targets=np.tile([100.,100.],(20,1))
        o,_,_,_=env.step([0.,0.])
        self.assertEqual(o.radio[:,0,4].sum(),20)
        self.assertEqual(o.own[6],0.)
        self.assertTrue(np.isfinite(o.own).all())
        x=env.reset(seed=21001)
        self.assertFalse(x.radio.any() or x.service.any() or x.coverage.any())
        self.assertEqual(x.own[8],.5)

    def test_terminal(self):
        env=PublicEnv()
        env.reset(seed=21000)
        env._plant.steps=599
        o,_,term,trunc=env.step([0.,0.])
        self.assertTrue(trunc and not term)
        self.assertEqual(o.own[5],1500.)
        with self.assertRaises(RuntimeError):
            env.step([0.,0.])
