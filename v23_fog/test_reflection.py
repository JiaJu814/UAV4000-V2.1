import unittest
import numpy as np
from .reflection import Reflect


class TestReflection(unittest.TestCase):
    def test_controls(self):
        p=np.array([4000.,4000.])
        u=np.array([.3,.4])
        for mode in ("none","instant","latched"):
            a=Reflect(mode)
            np.testing.assert_equal(a(p,u),u if mode=="none" else -u)
            np.testing.assert_equal(a(p-1,u),-u if mode=="latched" else u)
            np.testing.assert_equal(a(np.zeros(2),u),u)
            np.testing.assert_equal(a(p,u*0),u*0)
            np.testing.assert_equal(u,[.3,.4])

    def test_lanes(self):
        a,b=Reflect("latched"),Reflect("latched")
        u=np.ones(2)
        np.testing.assert_equal(a(np.array([300.,4000.]),u),[1,-1])
        np.testing.assert_equal(b(u,u),u)
        np.testing.assert_equal(a(u,u),[1,-1])
        a.reset()
        np.testing.assert_equal(a(u,u),u)
        self.assertEqual(a.events,0)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            Reflect("instant")(np.ones(2),np.array([0.,np.nan]))

