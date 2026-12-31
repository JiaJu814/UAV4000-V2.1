"""Unit tests for V2.2-E21 hybrid H3 boundary-unlock polar PPO."""
import math
import unittest

import numpy as np
import torch

from . import e12, e16, e20, e21


class BoundaryUnlockTests(unittest.TestCase):
    def test_freeze_and_identity(self):
        spec = e21.frozen_config()
        self.assertEqual(spec["experiment"], "V2.2-E21")
        self.assertEqual(spec["heading_rule"], "H3_boundary_unlock")
        self.assertEqual(spec["cfg"]["world"]["obs_dim"], 87)
        jobs, digest = e21.plan()
        self.assertEqual(list(jobs), [e21.KEY])
        self.assertEqual(len(digest), 64)
        self.assertNotEqual(jobs[e21.KEY].identity(), e20.plan()[0][e20.KEY].identity())
        self.assertNotEqual(jobs[e21.KEY].identity(), e16.plan()[0][e16.KEY].identity())

    def test_h3_interior_matches_h0_and_probes_pass(self):
        # Interior (hit_wall=False, ||v||>eps) must match H0_E12 identically.
        v = np.array([12.0, -5.0])
        a = np.array([0.3, 0.7])
        h_h3 = e21.boundary_unlock_heading(0.4, a, v, hit_wall=False)
        h_h0 = e12.next_heading(0.4, v)
        self.assertEqual(h_h3, h_h0)
        # Wall hit unlocks even with nonzero tangent speed.
        h_wall = e21.boundary_unlock_heading(math.pi / 6.0, [0.0, 0.15], [10.0, 0.0], hit_wall=True)
        self.assertAlmostEqual(h_wall, math.pi / 6.0 + 0.15 * math.pi, places=12)
        # Zero speed unlocks even if hit_wall=False.
        h_zero = e21.boundary_unlock_heading(math.pi / 4.0, [0.0, -0.1], [0.0, 0.0], hit_wall=False)
        self.assertAlmostEqual(h_zero, math.pi / 4.0 - 0.1 * math.pi, places=12)
        probes = e21.h3_dynamics_and_probes()
        self.assertTrue(probes["ok"], probes)
        self.assertIsNotNone(probes["corner_escape_step"])
        self.assertIsNotNone(probes["north_wall_escape_step"])

    def test_batch_step_and_restore(self):
        cfg = e21.make_config()
        batch = e21.BoundaryUnlockBatch(cfg, seed=42, lanes=2)
        self.assertEqual(batch.frame[0].shape, (2, 87))
        act = torch.tensor([[0.2, 0.1], [-0.1, -0.2]], dtype=torch.float32)
        t = batch.step(act)
        self.assertEqual(t.next_frame[0].shape, (2, 87))
        snap = batch.snapshot()
        batch2 = e21.BoundaryUnlockBatch(cfg, seed=42, lanes=2)
        batch2.restore(snap)
        np.testing.assert_allclose(batch2.heading, batch.heading, atol=0.0)


if __name__ == "__main__":
    unittest.main()
