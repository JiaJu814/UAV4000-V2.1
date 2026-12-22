"""Run in a separate target-machine process; the old 76D adapter sets global widths."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from uav_cont.agents import ContinuousPPO
from uav_cont.training_config import ContinuousTrainConfig
from v21_final.training import init_dim
from . import checkpoint
from .__main__ import expected_updates
from .batch import FlightBatch, Transition
from .learners import BatchedPPO, BatchReplay, PPOCollector, SACCollector, updates_due


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_dim()

    def test_update_budget(self):
        cfg = ContinuousTrainConfig()
        for n in (1, 8, 16):
            for steps in (20000, 160000):
                actual = sum(updates_due(i, i + n, cfg) for i in range(0, steps, n))
                self.assertEqual(actual, (steps - 10000) // 2)
                self.assertEqual(expected_updates(steps, "PPO", cfg), steps // 20)

    def test_lane_gae(self):
        cfg = ContinuousTrainConfig()
        batched = BatchedPPO(cfg, 42)
        serial = ContinuousPPO(cfg, 42)
        r = np.arange(12, dtype=np.float32).reshape(6, 2)
        v = r * 0.1
        done = np.zeros_like(r, dtype=bool)
        done[1, 1] = done[3, 0] = True
        last = np.array([17., 35.], dtype=np.float32)
        adv, returns = batched._gae(r, v, done, last)
        for j in range(2):
            ref = serial._gae(r[:, j], v[:, j], done[:, j], last[j])
            for matrix, expected in zip((adv, returns), ref):
                np.testing.assert_allclose(matrix.reshape(6, 2)[:, j], expected)

    def test_reset_keeps_terminal_transition(self):
        env = FlightBatch("M3E", 40, 42, 2)
        env.envs[0].steps = 599
        result = env.step(np.zeros((2, 2), np.float32))
        np.testing.assert_array_equal(result.truncated, [True, False])
        self.assertEqual(result.next_obs[0, 74], 0.)
        self.assertEqual(env.obs[0, 74], 1.)
        self.assertEqual(env.envs[1].steps, 1)

    def test_ring_wrap(self):
        pool = BatchReplay(5, 1)
        for i in (0, 3):
            x = np.repeat(np.arange(i, i + 3, dtype=np.float32)[:, None], 76, axis=1)
            f = np.zeros(3, bool)
            pool.add_batch(x, x[:, :2], Transition(x + 10, x[:, 0], f, f))
        self.assertEqual((pool.pos, len(pool)), (1, 5))
        np.testing.assert_array_equal(pool.data[:, 0].numpy(), [5, 1, 2, 3, 4])
        np.testing.assert_array_equal(pool.data[:, 76].numpy(), [15, 11, 12, 13, 14])

    def test_mid_rollout_and_replay_restore(self):
        # Tiny fixture exercises an optimizer update before AND after the restart.
        cfg = ContinuousTrainConfig(rollout_size=4, mini_batch_size=2,
                                    warmup=2, batch_size=2, buffer_size=12)
        for factory in (PPOCollector, SACCollector):
            with self.subTest(factory=factory), tempfile.TemporaryDirectory() as path:
                env = FlightBatch("M3E", 40, 42, 2)
                learner = factory(cfg, 42, "cpu", 2)
                for i in (0, 2, 4):
                    learner.tick(env, i)
                checkpoint.save(Path(path), {}, 6, env, learner)
                loss = learner.tick(env, 6)
                clone = factory(cfg, 42, "cpu", 2)
                copy_env = FlightBatch("M3E", 40, 42, 2)
                self.assertEqual(checkpoint.restore(Path(path), {}, copy_env, clone), 6)
                self.assertAlmostEqual(loss, clone.tick(copy_env, 6), places=5)
                np.testing.assert_allclose(env.obs, copy_env.obs)
                self.assertEqual(learner.agent.updates, clone.agent.updates)
                for x, y in zip(learner.agent.actor.parameters(), clone.agent.actor.parameters()):
                    torch.testing.assert_close(x, y)
