"""Unit tests for V2.2-E20 (87-dim Markov polar PPO + H2 command-axis heading)."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import e13, e16, e20
from .learners import expected_updates
from .networks import Actor, Critic, weight_hash


class MarkovPolarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_freeze_and_identity(self):
        spec = e20.frozen_config()
        jobs, digest = e20.plan()
        self.assertEqual(list(jobs), [e20.KEY])
        job = jobs[e20.KEY]
        self.assertEqual((job.algo, job.seed, job.device, job.lanes, job.budget),
                         ("PPO", 42, "cuda", 16, 160000))
        self.assertEqual(job.cfg.world.obs_dim, 87)
        self.assertEqual(job.cfg.network.mlp_projection, (87, 128))
        c = job.cfg.network.schedule
        self.assertEqual((c.gamma, c.rollout_size, c.gae_lambda, c.mini_batch_size, c.update_epochs),
                         (.99, 2000, .95, 100, 5))
        self.assertEqual(expected_updates(job.budget, "PPO", c), 8000)
        ident = job.identity()
        self.assertEqual(ident["heading_rule"], "H2_command_axis")
        self.assertEqual(ident["heading_obs"], "cos_sin_h_append_85_87")
        self.assertNotEqual(ident, e16.E16Job().identity())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("freeze.txt", "plan.md", "config.yaml"):
                (root / name).write_bytes((e20.PLAN / name).read_bytes())
            self.assertEqual(e20.frozen_config(root), spec)
            (root / "config.yaml").write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "config.yaml"):
                e20.frozen_config(root)

    def test_zero_padded_init_matches_e16(self):
        torch.manual_seed(42)
        a16 = Actor(e16.make_config(), "PPO")
        c16 = Critic(e16.make_config())
        torch.manual_seed(42)
        a20 = e20.Actor87(e20.make_config(), "PPO")
        c20 = e20.Critic87(e20.make_config())
        for m16, m20 in ((a16, a20), (c16, c20)):
            s16, s20 = m16.state_dict(), m20.state_dict()
            self.assertEqual(set(s16), set(s20))
            for k in s16:
                if k == "encoder.mlp.0.weight":
                    self.assertEqual(s20[k].shape, (128, 87))
                    self.assertTrue(torch.equal(s20[k][:, :85], s16[k]))
                    self.assertTrue(torch.equal(s20[k][:, 85:], torch.zeros(128, 2)))
                else:
                    self.assertTrue(torch.equal(s20[k], s16[k]), k)
        # Forward parity when base 85 dims match and extra 2 dims are arbitrary (weights are 0).
        vec85 = torch.randn(4, 85)
        cov = torch.zeros(4, 40, 40, dtype=torch.uint8)
        vec87 = torch.cat((vec85, torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])), dim=-1)
        self.assertTrue(torch.allclose(a16(vec85, cov), a20(vec87, cov), atol=1e-7))
        self.assertTrue(torch.allclose(c16(vec85, cov), c20(vec87, cov), atol=1e-7))

    def test_batch_step_reset_and_restore(self):
        cfg = e20.make_config()
        flights = e20.MarkovPolarBatch(cfg, 42, 16)
        learner = e20.PPO87(cfg, 42, "cpu", 16)
        self.assertEqual(flights.frame[0].shape, (16, 87))
        self.assertTrue(torch.allclose(flights.frame[0][:, 85:], torch.tensor([1.0, 0.0]).expand(16, 2)))
        # Command a turn of +0.5*pi (90 deg) on lane 1, and -0.25*pi on lane 2.
        actions = torch.zeros(16, 2)
        actions[1, 1] = 0.5
        actions[2, 1] = -0.25
        t = flights.step(actions)
        flights.frame = t.next_frame
        self.assertAlmostEqual(flights.heading[1], math.pi / 2)
        self.assertAlmostEqual(flights.heading[2], -math.pi / 4)
        self.assertTrue(torch.allclose(flights.frame[0][1, 85:], torch.tensor([0.0, 1.0]), atol=1e-6))
        self.assertTrue(torch.allclose(
            flights.frame[0][2, 85:],
            torch.tensor([math.cos(-math.pi / 4), math.sin(-math.pi / 4)]),
            atol=1e-6,
        ))
        # Snapshot & restore preserves heading and 87-dim frame exactly.
        restored = e20.MarkovPolarBatch(cfg, 42, 16)
        restored.restore(flights.snapshot())
        self.assertEqual(restored.heading.tolist(), flights.heading.tolist())
        self.assertTrue(torch.equal(restored.frame[0], flights.frame[0]))
        self.assertTrue(torch.equal(restored.frame[1], flights.frame[1]))
        # Trigger an early episode reset on lane 0 during tick() and verify heading resets to 0.
        flights.envs[0].remaining = 1.0
        flights.heading[0] = 1.23
        _, episodes = flights.tick(learner, 0)
        self.assertTrue(any(ep["lane"] == 0 for ep in episodes))
        self.assertEqual(flights.heading[0], 0.0)
        self.assertTrue(torch.allclose(flights.frame[0][0, 85:], torch.tensor([1.0, 0.0]), atol=1e-6))

    def test_validate_markov_polar_and_corner_turn(self):
        cfg = e20.make_config()
        actor = e20.Actor87(cfg, "PPO").eval()
        with torch.no_grad():
            for p in actor.parameters():
                p.zero_()
            # Constant small right turn a1 = tanh(-0.1) so heading rotates smoothly.
            actor.mean.bias[1] = -0.1
        original_step = e13.FogEnv.step

        def early(env, action):
            if env.steps >= 5:
                env.remaining = 1.0
            return original_step(env, action)

        with patch.object(e13.FogEnv, "step", early):
            data = e20.validate_markov_polar(actor, [23000, 23001], steps=40000)
        self.assertEqual(data["steps"], 40000)
        self.assertEqual(data["actor_sha256"], weight_hash(actor))
        self.assertEqual(data["gates"]["n"], 2)
        self.assertEqual([r["map_seed"] for r in data["rows"]], [23000, 23001])


if __name__ == "__main__":
    unittest.main()
