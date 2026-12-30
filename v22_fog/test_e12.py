"""Frozen, CPU-only E12 checks. No optimizer or episode rollout."""
import math
import unittest

import numpy as np
import torch

from . import e12 as audit


class ActionTests(unittest.TestCase):
    def test_disk_witness_and_relative_turn(self):
        for heading in (0., math.pi/2, -2.7, math.pi):
            for radius in (0., 1e-10, .25, 1.):
                for angle in np.linspace(-math.pi, math.pi, 37):
                    u = radius * np.array([math.cos(angle), math.sin(angle)])
                    b = audit.inverse_polar(20*u, heading)
                    self.assertLessEqual(max(map(abs, b)), 1 + audit.TOL)
                    np.testing.assert_allclose(audit.polar_target(b, heading),
                                               audit.world_target(u), atol=audit.TOL, rtol=0)
        np.testing.assert_allclose(audit.polar_target((0, .5), math.pi/2), [-10, 0])
        np.testing.assert_allclose(audit.polar_target((2, -2)), [-20, 0])
        np.testing.assert_allclose(audit.world_target((1, 1)), np.full(2, math.sqrt(200)))

    def test_bad_inputs(self):
        for bad in ((0., np.nan), (np.inf, 0.), (-np.inf, 0.), (1.,), 1.):
            for decode in (audit.world_target, audit.polar_target):
                with self.assertRaises(ValueError):
                    decode(bad)
        with self.assertRaises(ValueError):
            audit.polar_target((0., 0.), math.nan)

    def test_paired_multistep(self):
        result = audit.dynamics()
        self.assertEqual(result["steps"], 256*4 + 10*4)
        self.assertGreaterEqual(result["walls"], 8)
        self.assertLessEqual(max(result["max_abs"].values()), audit.TOL)

    def test_partial_ramp_and_wall(self):
        # From rest to 2.46 m/s in 1.23 s, then cruise.
        p = np.array([10., 20.])
        (end, v), wall, data = audit.motion(p, np.zeros(2), (.123, 0.))
        self.assertFalse(wall)
        self.assertAlmostEqual(data["ramp_s"], 1.23)
        self.assertTrue(np.isclose(data["time_s"], 1.23, atol=1e-12, rtol=0).any())
        np.testing.assert_allclose(end-p, [2.46*(2.5-1.23/2), 0.])
        np.testing.assert_allclose(v, [2.46, 0.])
        # Hard edge cancels only the outward component, even for an oblique hit.
        for sign in (-1, 1):
            initial = np.array([sign*12., 16.])
            start = np.array([2000 + sign*1999., 2000.])
            h = audit.next_heading(0., initial)
            for action in (initial/20, audit.polar_target((1., 0.), h)/20):
                (end, v), wall, _ = audit.motion(start, initial, action)
                self.assertTrue(wall)
                np.testing.assert_allclose(end, [2000 + sign*2000., 2040.], atol=1e-10)
                np.testing.assert_allclose(v, [0., 16.], atol=1e-10)

    def test_stop_turn_restart(self):
        result = audit.heading_checks()
        self.assertEqual(result["rest_m"], 0.)
        self.assertEqual(result["threshold_jump_rad"], math.pi)
        self.assertLessEqual(result["seam_mps"], audit.TOL)
        h = math.pi/2
        p = np.array([500., 500.])
        v = np.array([0., 2.])
        # Zero command while moving still brakes over one metre.
        for turn in (-1., 1.):
            (p, v), hit, _ = audit.motion(p, v, audit.polar_target((-1., turn), h)/20)
            h = audit.next_heading(h, v)
            self.assertFalse(hit)
            self.assertEqual(h, math.pi/2)
            np.testing.assert_array_equal(p, [500., 501.])
        np.testing.assert_allclose(audit.polar_target((0., 0.), h), [0., 10.])


class PriorTests(unittest.TestCase):
    def test_histogram_excludes_rest_and_counts_rim(self):
        x = np.array([[0., 0.], [20., 0.], [0., 20.], [0., -20.], [-20., 0.]])
        stats = audit.distribution(x)
        self.assertAlmostEqual(stats["zero"], .2)
        self.assertAlmostEqual(stats["saturated"], .8)
        self.assertAlmostEqual(stats["angle_tv"], 1-4/36)
        self.assertAlmostEqual(stats["coverage"], 4/360)
        np.testing.assert_allclose(stats["q_mps"], [4., 20., 20.])

    def test_same_actor_and_paired_priors(self):
        evidence, raw = audit.policy_checks()
        self.assertEqual(evidence["layer_norm"], [])
        self.assertEqual(evidence["hidden_dim"], 256)
        self.assertEqual(evidence["hidden_max_abs"], 0.)
        self.assertEqual(raw.device.type, "cpu")
        self.assertFalse(raw.requires_grad)
        self.assertEqual(tuple(raw.shape), (16384, 2))
        groups = audit.priors(raw)
        self.assertEqual(set(groups), {"uniform", "ppo_tanh", "ppo_clip"})
        for group in groups.values():
            for key, value in group["polar_minus_world"].items():
                np.testing.assert_allclose(value, np.subtract(group["polar"][key],
                                                               group["world"][key]))
        self.assertEqual(groups["ppo_tanh"]["polar"],
                         audit.distribution(audit.polar_target(torch.tanh(raw).numpy())))
        self.assertEqual(groups["ppo_clip"]["world"],
                         audit.distribution(audit.world_target(raw.numpy())))


if __name__ == "__main__":
    unittest.main()
