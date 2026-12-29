"""E139 public-state probes and live mission regressions. No results CSV required."""
from types import SimpleNamespace
import unittest

import numpy as np
from uav_cont.geometry import trajectory
from .precheck139 import GROUPS, NEW, Legacy, Tracker, check_freeze, run, sweep


def probe(path, group, case, waits=40):
    cls = Legacy if group in ("C2", "P2+") else Tracker
    ctrl = cls(group, *path, lambda _: False)
    ctrl.leg = 2
    ctrl.j = j = 40 if case == "NE4" else ctrl.ends[1]+3
    ctrl.waits = waits if case == "NE4" else 0
    v0 = 16.82 if case == "NE4" else 12.61
    own = np.array([*path[2][j], v0, 0., 210000., j*2.5], np.float32)
    svc = np.zeros((20, 2), np.float32)
    svc[:5 if case == "NE4" else 2, 0] = 5
    svc[0, 1] = 1
    u, mode = ctrl.step(SimpleNamespace(own=own, service=svc))
    _, _, v, wall = trajectory(own[:2], own[2:4], u)
    assert not wall
    return dict(case=case, group=group, waits=ctrl.waits, mode=mode, stops=ctrl.stops,
                pause=int(ctrl.pause), j0=j, j1=ctrl.j, speed_mps=float(np.linalg.norm(v)))


class Checks139(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check_freeze()
        cls.path = sweep()

    def live(self, name, group):
        row, t = run("dev" if name == 23000 else "fixture", name, group, self.path)
        print("live139", name, group, *(row[k] for k in
              ("steps", "win", "done", "lost_s", "direct", "mismatch_steps", "max_leg_stops")))
        self.assertLessEqual(row["holds"], 40)
        self.assertEqual(row["walls"], 0)
        return row, t

    def test_dev23000(self):
        for group in GROUPS[4:]:
            r, _ = self.live(23000, group)
            self.assertEqual((r["win"], r["done"], r["found"]), (1, 20, 20))
            self.assertEqual(r["mismatch_steps"], 0)

    def residual(self, name, at, mismatch):
        for group in ("P2+", "L0", "L1", "C3", "L2", "P3"):
            r, _ = self.live(name, group)
            if group in ("P2+", "L0", "L1"):
                self.assertEqual((r["public_win"], r["win"], r["done"]), (1, 0, 19))
                self.assertAlmostEqual(r["lost_s"], 5e-8, delta=1e-11)
                self.assertEqual(r["direct"], at-2 if group == "L1" else at)
                self.assertEqual(r["mismatch_steps"], mismatch)
            else:
                self.assertEqual((r["win"], r["direct"]), (1, 0))
                self.assertLess(r["public_step"], r["strict_step"])
                self.assertEqual(r["risk_lock"], int(group != "C3"))

    def test_ne1(self):
        self.residual("NE1", 74, 529)

    def test_rounding_control(self):
        r, _ = self.live("rounded", "P2+")
        self.assertEqual((r["win"], r["mismatch_steps"]), (1, 0))

    def test_ne2(self):
        self.residual("NE2", 84, 519)

    def test_ne3(self):
        for g in ("C2", "P2+", "F", *NEW):
            r, t = self.live("NE3", g)
            if g in NEW or g == "F":
                self.assertEqual((r["win"], r["done"]), (1, 20))
                self.assertGreaterEqual(r["filtered"], 3)
                self.assertLess(r["max_leg_stops"], 4)
            else:
                self.assertEqual((r["win"], r["done"], r["max_leg_stops"]), (0, 15, 4))
                self.assertAlmostEqual(r["lost_s"], 20.689, delta=.001)
                self.assertEqual([b[0] for b in t["brakes"][1:4]], [44, 60, 76])

    def test_ne4(self):
        for g in GROUPS[2:]:
            for w in (39, 40):
                r = probe(self.path, g, "NE4", w)
                brake = w < 40 or g not in NEW
                self.assertEqual((r["mode"], r["pause"], r["stops"], r["waits"]),
                                 ("brake" if brake else "slow", int(brake), int(brake), w))

    def test_cursor_and_speed(self):
        for g in GROUPS[2:]:
            r = probe(self.path, g, "R4")
            self.assertEqual((r["speed_mps"], r["mode"]), (15., "slow"))
            self.assertEqual(r["j1"]-r["j0"], int(g not in NEW))
        ctrl = Tracker("P3", *self.path)
        ctrl.step(SimpleNamespace(own=np.array([0, 0, 0, 0, 210000, 0, np.nan]),
                                  service=np.zeros((20, 2), np.float32)))
        self.assertEqual(ctrl.j, 1)

    def test_ce4(self):
        for g in ("L2", *NEW):
            r, t = self.live("CE4", g)
            self.assertEqual((r["win"], t["brakes"][0][4:]), (1, [10, 10]))
            self.assertLessEqual(r["steps"], 599)

    def test_ce5(self):
        for g in ("LX", "L0", "L1", "L2", *NEW):
            r, _ = self.live("CE5", g)
            self.assertEqual(r["win"], int(g not in ("LX", "L0")))
            self.assertGreater(r["mismatch_steps"], 0)
