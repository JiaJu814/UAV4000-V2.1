"""Unit tests for V2.2-E23 exploration reward rebalance."""
import unittest

import numpy as np

from . import e16, e23
from .reward import StepGoal, rewards


class RewardRebalanceTests(unittest.TestCase):
    def test_freeze_and_r_eval_invariance(self):
        spec = e23.frozen_config()
        self.assertEqual(spec["experiment"], "V2.2-E23")
        self.assertEqual(spec["cfg"]["rewards"]["coverage"], 80)
        self.assertEqual(spec["cfg"]["rewards"]["discovery"], 1.5)
        self.assertEqual(spec["cfg"]["rewards"]["discovery_cap"], 30)
        cfg16 = e16.make_config()
        cfg23 = e23.make_config()
        goal = StepGoal(None, 0.0, False)
        pos = np.array([1000.0, 1000.0])
        t16 = rewards(cfg16, goal, pos, k_done=0, step_energy_j=300.0, hit_wall=False,
                      terminal=0.0, dt_rx_s=0.0, query_completed=True,
                      new_cells=1600, new_found=1, ep_cov_r=0.0, ep_nf_r=0.0)
        t23 = rewards(cfg23, goal, pos, k_done=0, step_energy_j=300.0, hit_wall=False,
                      terminal=0.0, dt_rx_s=0.0, query_completed=True,
                      new_cells=1600, new_found=1, ep_cov_r=0.0, ep_nf_r=0.0)
        # r_eval must be bit-for-bit identical; only r_train coverage/discovery terms increase.
        self.assertEqual(t16["r_eval"], t23["r_eval"])
        self.assertAlmostEqual(t23["coverage_bonus"], 10.0 * t16["coverage_bonus"], places=12)
        self.assertAlmostEqual(t23["discovery_bonus"], 1.5, places=12)
        jobs, digest = e23.plan()
        self.assertEqual(list(jobs), [e23.KEY])
        self.assertEqual(len(digest), 64)
        self.assertNotEqual(jobs[e23.KEY].identity(), e16.plan()[0][e16.KEY].identity())


if __name__ == "__main__":
    unittest.main()
