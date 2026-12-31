"""Unit tests for V2.2-E24 ego-frame public frontier/wall features + H3."""
import math
import unittest

import numpy as np
import torch

from . import e23, e24


class EgoFrontierTests(unittest.TestCase):
    def test_freeze_and_identity(self):
        spec = e24.frozen_config()
        self.assertEqual(spec["experiment"], "V2.2-E24")
        self.assertEqual(spec["cfg"]["world"]["obs_dim"], 101)
        self.assertEqual(spec["cfg"]["rewards"]["coverage"], 80)
        jobs, digest = e24.plan()
        self.assertEqual(list(jobs), [e24.KEY])
        self.assertEqual(len(digest), 64)
        self.assertNotEqual(jobs[e24.KEY].identity(), e23.plan()[0][e23.KEY].identity())

    def test_ego_features_geometry_and_bounds(self):
        cov_empty = np.zeros((40, 40), dtype=np.float32)
        cov_full = np.full((40, 40), 100.0, dtype=np.float32)
        # At center (2000, 2000) facing east (h=0): all 4 wall rays = 0.5
        f0 = e24.ego_features([2000.0, 2000.0], cov_empty, 0.0)
        self.assertEqual(f0.shape, (16,))
        self.assertAlmostEqual(float(f0[0]), 1.0, places=6)
        self.assertAlmostEqual(float(f0[1]), 0.0, places=6)
        np.testing.assert_allclose(f0[2:6], [0.5, 0.5, 0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(f0[6:14], np.ones(8), atol=1e-5)

        # Full coverage -> all sectors 0, centroid (0, 0)
        ff = e24.ego_features([1000.0, 3000.0], cov_full, math.pi / 2.0)
        np.testing.assert_allclose(ff[6:16], np.zeros(10), atol=1e-6)
        # Facing north at (1000, 3000): front=1000/4000=0.25, left(west)=0.25, back(south)=0.75, right(east)=0.75
        np.testing.assert_allclose(ff[2:6], [0.25, 0.25, 0.75, 0.75], atol=1e-6)

        # Unexplored only in east half while facing north -> centroid points right (0, -1) in ego frame
        cov_west_done = np.zeros((40, 40), dtype=np.float32)
        cov_west_done[:, :20] = 100.0
        fn = e24.ego_features([2000.0, 2000.0], cov_west_done, math.pi / 2.0)
        self.assertLess(float(fn[15]), -0.95)  # ego-right is -y

    def test_batch_step_and_restore(self):
        cfg = e24.make_config()
        batch = e24.EgoFrontierBatch(cfg, seed=42, lanes=2)
        self.assertEqual(batch.frame[0].shape, (2, 101))
        t = batch.step(torch.tensor([[0.2, 0.1], [-0.1, -0.2]], dtype=torch.float32))
        self.assertEqual(t.next_frame[0].shape, (2, 101))
        snap = batch.snapshot()
        batch2 = e24.EgoFrontierBatch(cfg, seed=42, lanes=2)
        batch2.restore(snap)
        np.testing.assert_allclose(batch2.heading, batch.heading, atol=0.0)


if __name__ == "__main__":
    unittest.main()
