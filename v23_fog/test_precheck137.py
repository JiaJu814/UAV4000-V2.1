"""Numerical and trajectory fixtures, no training, maps or network calls."""
import unittest
from types import SimpleNamespace

import numpy as np
from uav_cont.config import get_spec
from uav_cont.energy import _calibrated_params
from uav_cont.geometry import trajectory
from .semantics96 import sample
from .precheck137 import (OUT, SPLITS, VERSION, check_freeze, compare, public_done,
                          public_land, random_layout, read, sweep)
from .track137 import Tracker, approach, direct_plan, excursion, travel, STEP_J


class Checks(unittest.TestCase):
    def test_legacy(self):
        check_freeze()
        checks = compare(read(OUT/"legacy.csv"))
        self.assertEqual(len(checks), 140)
        self.assertEqual(sum(c["exact_fields"] for c in checks), 1930)
        print("Local frozen functions exact. Historical CSV unequal fields:",
              sum(c["archive_diff"] for c in checks))

    def test_e96(self):
        base, _ = sample(3.)
        frame, strict = sample(3.+5e-8)
        self.assertTrue(all(np.array_equal(x, y) for x,y in zip(base,frame)))
        self.assertEqual((strict["done"], strict["success"]), (19,0))
        s = frame.service
        spec = get_spec("DJI M3E")
        self.assertFalse(public_done(s))
        self.assertFalse(public_land(s, np.zeros(2), 5000, 600, spec))
        for x, e, expected in [(20.,0.,True), (20.001,0.,False), (0.,-.01,False)]:
            self.assertEqual(public_land(s,np.array([x,0.]),spec.landing_energy_j+e,600,spec,VERSION),expected)
        other = sample(3.+float(np.spacing(np.float32(3))))[0].service
        self.assertFalse(public_done(other,VERSION))
        s = s.copy()
        s[0] = 0
        self.assertFalse(public_done(s,VERSION))
        for val in (-1.,6.,np.inf,np.nan):
            s[0,1] = val
            with self.assertRaises(ValueError):
                public_done(s,VERSION)
        with self.assertRaises(ValueError):
            public_done(other,"v2")

    def test_brake_and_late_contact(self):
        x = np.array([1000.,1000.])
        v = np.array([17.,0.])
        for _ in range(4):
            _,path,v,wall = trajectory(x,v,[0.,0.])
            x = path[-1]
            self.assertFalse(wall)
        self.assertAlmostEqual(x[0]-1000,72.25)
        self.assertEqual(np.linalg.norm(v),0.)
        # An exit 100 m ahead is reachable now, but one cruise step later it is not.
        self.assertLess(72.25,100)
        self.assertGreater(42.5+72.25,100)
        for h in (500,598,599):
            chord = 2*np.sqrt(600**2-h**2)
            print("offset",h,"chord m",round(chord,4),"margin after one step",round(chord-42.5-72.25,4))
        self.assertLess(2*np.sqrt(600**2-599**2),72.25)

    def test_power_reserve(self):
        spec = get_spec("DJI M3E")
        p0, pi, drag = _calibrated_params(spec.hover_power_w,spec.cruise_power_20ms_w)
        # Profile/drag increase, induced term decreases. Interval upper bounds.
        edges = np.linspace(0,17,171)
        lo,hi = edges[:-1],edges[1:]
        y = lo**2/(2*4.03**2)
        bound = p0*(1+3*(hi/120)**2)+drag*hi**3+pi*np.sqrt(np.sqrt(1+y*y)-y)
        self.assertLess(max(bound)+.5,STEP_J/2.5)
        self.assertFalse(Tracker.room(100,501,99999))
        self.assertFalse(Tracker.room(100,400,1000))

    def test_direct_and_yaw(self):
        for x, v in [([2040.,3500.],[-17.,0.]),([180.,3500.],[0.,0.]),([3800.,1000.],[0.,17.])]:
            x,v = np.array(x),np.array(v)
            plan = direct_plan(x,v)
            for i,u in enumerate(plan):
                _,path,v,wall = trajectory(x,v,u)
                self.assertFalse(wall)
                x = path[-1]
                if i < len(plan)-1:
                    self.assertGreater(np.linalg.norm(x),20)
            self.assertAlmostEqual(np.linalg.norm(x),18.5)
            self.assertEqual(np.linalg.norm(v),0)
        x = np.array([500.,3500.])
        positions = []
        for u in excursion(np.array([1.,0.]),x):
            _,path,v,wall = trajectory(x,v,u)
            x = path[-1]
            positions.append(x[1])
        self.assertEqual(positions,[3506.,3510.,3504.,3500.])
        self.assertTrue(np.all(v == 0))

    def test_approach(self):
        for v in (0.,4.,12.,17.):
            for q in (0.,.1,1.,10.,42.,85.,2900.):
                L = v*v/4+q
                w = approach(L,v,17)
                actual = max(w,v-5.)
                self.assertLessEqual(travel(v,actual)+actual**2/4,L+1e-6)

    def test_tracker(self):
        points, actions, pos = sweep()
        for group in ("C","C偏航","P0+"):
            ctrl = Tracker(group,points,actions,pos,lambda s:False)
            x,v = np.zeros(2),np.zeros(2)
            modes = []
            for t in range(600):
                svc = np.zeros((20,2),np.float32)
                if t >= 45:
                    svc[:10,0] = 5.
                    svc[:10,1] = min(5.,(t-44)*.25)
                own = np.array([*x,*v,220000.,2.5*t],np.float32)
                u,mode = ctrl.step(SimpleNamespace(own=own,service=svc))
                modes.append(mode)
                _,path,v,wall = trajectory(x,v,u)
                self.assertFalse(wall)
                x = path[-1]
                if mode == "idle":
                    break
            self.assertIn("brake",modes)
            self.assertEqual(modes.count("yaw"),0 if group=="C" else 4)
            self.assertLess(np.linalg.norm(x-[5.,17.]),.003)
            self.assertLess(np.linalg.norm(v),1e-6)

    def test_generator(self):
        edges = []
        for seed in SPLITS["random"]:
            xy,need,meta = random_layout(seed)
            self.assertTrue(np.array_equal(xy,random_layout(seed)[0]))
            self.assertEqual(len(np.unique(xy,axis=0)),20)
            self.assertTrue((need[:meta["k"]] >= 4.5).all())
            edges.append(meta["edge"])
        self.assertEqual([edges.count(k) for k in "SNWE"],[8,8,2,2])


if __name__ == "__main__":
    unittest.main()
