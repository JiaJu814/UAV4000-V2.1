"""Live CPU regressions, independent of previously generated E138 CSVs."""
import unittest
from types import SimpleNamespace

import numpy as np
from uav_cont.geometry import trajectory
from .precheck138 import NEW, OLD, VERSION, check_freeze, public_done, read, run, sweep
from .track137 import Tracker as Original
from .track138 import Tracker


def acceleration(path, group):
    cls = Tracker if group in NEW else Original
    ctrl = cls(group, *path, lambda _: False)
    ctrl.leg = 2
    ctrl.j = ctrl.ends[1]+3
    own = np.array([*path[2][ctrl.j], 12.61, 0., 210000., 2.5*ctrl.j], np.float32)
    svc = np.zeros((20, 2), np.float32)
    svc[:2, 0], svc[0, 1] = 5., 1.
    u, mode = ctrl.step(SimpleNamespace(own=own, service=svc))
    _, _, v, wall = trajectory(own[:2], own[2:4], u)
    assert not wall
    return float(np.linalg.norm(v)), mode


class Checks138(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check_freeze()
        cls.path = sweep()

    def mission(self, name, group):
        row, trace = run("dev" if name == 23000 else "fixture", name, group, self.path)
        print("live", name, group, row["steps"], row["win"], row["done"], row["lost_s"])
        self.assertLessEqual(row["holds"], 40)
        self.assertEqual(row["walls"], 0)
        return row, trace

    def test_dev_live(self):
        old = next(r for r in read(OLD/"pairs.csv") if r["seed"] == "23000" and r["group"] == "C")
        for group in ("C", *NEW):
            r, _ = self.mission(23000, group)
            self.assertEqual(r["map_hash"], old["map_hash"])
            self.assertEqual((r["win"], r["done"], r["found"]), (1, 20, 20))
            if group == "C":
                for k in ("steps", "energy_kJ", "first_s", "rx_s"):
                    self.assertEqual(str(r[k]), old[k])

    def test_multicluster(self):
        for name, count in (("CE2", 2), ("CE2T", 3), ("CE4", 2)):
            for g in NEW:
                r, trace = self.mission(name, g)
                self.assertEqual(r["win"], 1)
                self.assertGreaterEqual(r["max_leg_stops"], count)
                if name == "CE4":
                    self.assertEqual(trace["brakes"][0][4:], [10, 10])

    def test_residual_live(self):
        r, _ = self.mission("CE5", "B+直返")
        self.assertEqual((r["public_win"], r["win"], r["done"]), (1, 0, 19))
        self.assertAlmostEqual(r["lost_s"], 5e-8, places=11)
        for g in NEW:
            r, _ = self.mission("CE5", g)
            self.assertLess(r["public_step"], r["strict_step"])
            self.assertEqual((r["win"], r["direct"]), (1, 0))
            if g == "P2+":
                self.assertEqual(r["short_lock"], 1)

    def test_r4(self):
        for g in ("C", "P0+", *NEW):
            speed, mode = acceleration(self.path, g)
            print("R4", g, speed, mode)
            if g in NEW:
                self.assertLessEqual(speed, 15.)
                self.assertEqual(mode, "slow")
            else:
                self.assertAlmostEqual(speed, 16.82, places=2)

    def test_last_corner(self):
        ctrl = Tracker("P2+", *self.path, lambda s: public_done(s, VERSION))
        ctrl.leg, ctrl.j, ctrl.altered = 8, 415, True
        ctrl.complete_frames = 2
        ctrl.age[:] = 3
        svc = np.full((20, 2), 3., np.float32)
        own = np.array([150., 3500., 0., 0., 50000., 1200.], np.float32)
        u, mode = ctrl.step(SimpleNamespace(own=own, service=svc))
        self.assertEqual((ctrl.leg, ctrl.stats["direct"], mode), (9, 0, "scan"))
        np.testing.assert_array_equal(u, self.path[1][469])

    def test_bad_inputs(self):
        ctrl = Tracker("C2", *self.path)
        for val in (np.nan, np.inf, -np.inf):
            for field in ("own", "service"):
                frame = SimpleNamespace(own=np.zeros(11), service=np.zeros((20, 2), np.float32))
                getattr(frame, field).flat[-1] = val
                with self.assertRaises(ValueError):
                    ctrl.step(frame)
        self.assertEqual(ctrl.j, 0)

    def test_wait_and_energy_bound(self):
        ctrl = Tracker("C2", *self.path)
        ctrl.leg, ctrl.j = 2, 17
        for waits, energy in ((40, 210000.), (0, 100.)):
            ctrl.waits = waits
            frame = SimpleNamespace(own=np.array([150., 500., 0., 0., energy, 42.5]),
                                    service=np.tile([5., 0.], (20, 1)))
            _, mode = ctrl.step(frame)
            self.assertEqual(mode, "scan")
            self.assertEqual(ctrl.waits, waits)
            ctrl.j = 17
