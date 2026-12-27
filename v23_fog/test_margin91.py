import unittest
from .margin91 import Reflect, np
from .reflection import Reflect as Original


class TestMargin(unittest.TestCase):
    def test_boundary(self):
        controller=Reflect("margin")
        a=np.array([-0.2,0.5])
        np.testing.assert_array_equal(controller(np.array([600.,3400.]),a),-a)
        np.testing.assert_array_equal(controller(np.array([700.,3200.]),a),-a)
        np.testing.assert_array_equal(controller(np.array([4000.,0.]),a),a)
        self.assertEqual(controller.events,2)
        controller.reset()
        self.assertEqual(controller.events,0)
        np.testing.assert_array_equal(controller(np.array([601.,3399.]),a),a)
        with self.assertRaises(ValueError):
            controller(np.array([0.,np.nan]),a)
        with self.assertRaises(ValueError):
            controller(np.zeros(2),np.array([np.inf,0.]))

    def test_strict(self):
        a,b=Reflect("latched"),Original("latched")
        g=np.random.default_rng(42)
        for _ in range(600):
            xy=g.choice([0.,1.,600.,2000.,3400.,3999.,4000.],size=2)
            u=g.uniform(-1,1,2)
            np.testing.assert_array_equal(a(xy,u),b(xy,u))
            np.testing.assert_array_equal(a.sign,b.sign)
            self.assertEqual(a.events,b.events)
