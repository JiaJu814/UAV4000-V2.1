import unittest
import numpy as np
from v22_fog.config import FogConfig, PilotConfig
from v22_fog.reward import StepGoal, rewards
from v22_fog.reward_pilot import ARMS, plan


class RewardPilotTests(unittest.TestCase):
    def test_frozen(self):
        identities = []
        for exp in ARMS:
            jobs, digest = plan(exp)
            job = next(iter(jobs.values()))
            self.assertEqual(FogConfig.from_json(job.cfg.to_json()), job.cfg)
            identities.append(job.identity()["config_sha256"])
        self.assertEqual(len(set(identities)), 3)

    def test_isolation(self):
        def sample(cfg, collecting=True, start=500, end=400):
            return rewards(cfg, StepGoal(np.zeros(2), start, collecting), np.array([end,0]),
                           k_done=0, step_energy_j=0, hit_wall=False, terminal=0,
                           dt_rx_s=0, query_completed=True, new_cells=1600, new_found=1,
                           ep_cov_r=0, ep_nf_r=0)
        a,b,c = [PilotConfig("bilinear", arm=i) for i in "ABC"]
        self.assertEqual(sample(a), sample(FogConfig("bilinear")))
        self.assertEqual(sample(a,False), sample(b,False))
        self.assertEqual(sample(a)["r_eval"],sample(b)["r_eval"])
        self.assertAlmostEqual(sample(b)["r_train"],sample(b,end=500)["r_train"])
        self.assertAlmostEqual(sample(b,start=700,end=400)["r_train"],sample(a)["r_train"])
        self.assertEqual(sample(a)["coverage_bonus"],2*sample(c)["coverage_bonus"])
        self.assertEqual(sample(a)["discovery_bonus"],sample(c)["discovery_bonus"])
