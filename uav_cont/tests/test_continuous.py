"""Unit tests for Step 1 continuous 2D environment, P(v) calibration, and all 6 RL agents."""
import unittest
import numpy as np
import torch

from uav_cont.config import get_spec, RADII
from uav_cont.energy import flight_power_w, optimal_cruise_energy_per_m
from uav_cont.geometry import hits
from uav_cont.uav_env import UAVContEnv
from uav_cont.baselines import greedy_action
from uav_cont.training_config import ContinuousTrainConfig
from uav_cont.agents import SAC, TD3, DDPG, ContinuousPPO, ContinuousA2C, DiscreteDoubleDQN
from uav_cont.agents.replay_cont import ContinuousReplay
from uav_cont.agents.discrete_dqn import DiscreteReplay


class TestContinuousUAV(unittest.TestCase):
    def test_energy_endpoint_calibration(self):
        for drone in ("DJI M4E", "DJI M3E"):
            spec = get_spec(drone)
            self.assertAlmostEqual(flight_power_w(spec, 0.0), spec.hover_power_w, places=4)
            self.assertAlmostEqual(flight_power_w(spec, 20.0), spec.cruise_power_20ms_w, places=4)
            e_per_m, opt_v = optimal_cruise_energy_per_m(spec.hover_power_w, spec.cruise_power_20ms_w)
            self.assertGreater(opt_v, 5.0)
            self.assertLessEqual(opt_v, 20.0)
            self.assertGreater(e_per_m, 0.0)

    def test_segment_circle_no_tunneling(self):
        # Fast UAV moves from (0, 0) to (50, 0); target at (25, 5) with R=10m has a contact interval.
        targets = np.array([[25.0, 5.0], [25.0, 20.0]], dtype=np.float64)
        mask = np.array([1, 1], dtype=np.int8)
        collected = hits(np.array([0.0, 0.0]), np.array([50.0, 0.0]), targets, mask, 10.0)
        self.assertEqual(collected.tolist(), [0])

    def test_env_and_greedy_rollout(self):
        env = UAVContEnv(drone="DJI M4E", radius=RADII[0], seed=42)
        obs, info = env.reset()
        self.assertEqual(obs.shape, (68,))
        self.assertEqual(info["collected_nodes"], 0)
        for _ in range(10):
            obs, r, term, trunc, info = env.step(greedy_action(env))
            self.assertEqual(obs.shape, (68,))
            if term or trunc:
                break

    def test_ramp_cruise_and_reverse(self):
        from uav_cont.geometry import trajectory
        p = np.array([200., 200.])
        t, path, v, _ = trajectory(p, np.zeros(2), [1, 0])
        np.testing.assert_allclose(path[-1], [206.25, 200])
        np.testing.assert_allclose(v, [5, 0])
        _, path, _, _ = trajectory(p, np.zeros(2), [.1, 0])
        self.assertAlmostEqual(path[-1, 0], 204.)
        _, path, v, _ = trajectory(p, np.array([2., 0]), [-1, 0])
        self.assertAlmostEqual(path[-1, 0], 198.75)
        self.assertAlmostEqual(v[0], -3.)

    def test_contact_and_resume(self):
        from uav_cont.geometry import serve
        targets = np.array([[25., 10.], [25., 0.]])
        left = np.array([2., 3.5])
        points = np.array([[0., 0.], [50., 0.]])
        self.assertAlmostEqual(serve([0., 2.5], points, targets, 10., left), 1.)
        np.testing.assert_allclose(left, [2., 2.5])
        serve([0., 2.5], points[::-1], targets, 10., left)
        np.testing.assert_allclose(left, [2., 1.5])

    def test_serial_service_and_hover(self):
        env = UAVContEnv(radius=10)
        targets = np.full((20, 2), 1000.)
        targets[:2] = [[5., 0.], [0., 6.]]
        demand = np.full(20, 4.)
        demand[1] = 2.
        env.reset(targets=targets, service_s=demand)
        obs, _, _, _, info = env.step([0, 0])
        np.testing.assert_allclose(env.left_s[:2], [3.5, 0.])
        self.assertAlmostEqual(obs[44], .7, places=6)
        self.assertAlmostEqual(info['rx_s'], 2.5)
        self.assertAlmostEqual(info['hover_s'], 2.5)
        self.assertAlmostEqual(info['collect_energy_J'], 1.25)
        self.assertAlmostEqual(info['move_energy_J'], env.spec.hover_power_w * 2.5)
        env.step([0, 0])
        _, _, _, _, info = env.step([0, 0])
        self.assertAlmostEqual(info['rx_s'], 6.)
        self.assertEqual(info['collected_nodes'], 2)

    def test_identical_demands(self):
        a, b = UAVContEnv(seed=1), UAVContEnv(seed=2)
        a.reset()
        b.reset()
        targets = a.targets.copy()
        for env in (a, b):
            env.reset(seed=3002, targets=targets)
        np.testing.assert_equal(a.required_s, b.required_s)
        self.assertTrue(np.all((a.required_s >= 2) & (a.required_s <= 5)))

    def test_all_agents_smoke_update(self):
        cfg = ContinuousTrainConfig(steps=200, eval_every=200, warmup=10, batch_size=8,
                                    q_batch_size=8, rollout_size=20, mini_batch_size=10,
                                    update_epochs=2, a2c_rollout_size=20)
        env = UAVContEnv(drone="DJI M4E", radius=10.0, seed=42)
        obs, _ = env.reset()

        # Off-policy continuous agents
        replay = ContinuousReplay(64, 42, "cpu")
        for _ in range(12):
            a = np.array([0.5, 0.5], dtype=np.float32)
            nobs, r, term, trunc, _ = env.step(a)
            replay.add(obs, a, r, nobs, term, trunc)
            obs = env.reset()[0] if (term or trunc) else nobs
        for Cls in (SAC, TD3, DDPG):
            agent = Cls(cfg, 42, "cpu")
            act = agent.act(obs, explore=True)
            self.assertEqual(act.shape, (2,))
            loss = agent.update(replay.sample(8))
            self.assertTrue(np.isfinite(loss))

        # On-policy continuous agents
        for Cls in (ContinuousPPO, ContinuousA2C):
            agent = Cls(cfg, 42, "cpu")
            s_l, a_l, lp_l, r_l, v_l, d_l = [], [], [], [], [], []
            for _ in range(20):
                a, lp, v = agent.act(obs, explore=True)
                nobs, r, term, trunc, _ = env.step(a)
                s_l.append(obs); a_l.append(a); lp_l.append(lp)
                r_l.append(r); v_l.append(v); d_l.append(term or trunc)
                obs = env.reset()[0] if (term or trunc) else nobs
            loss = agent.update((
                np.asarray(s_l, dtype=np.float32), np.asarray(a_l, dtype=np.float32),
                np.asarray(lp_l, dtype=np.float32), np.asarray(r_l, dtype=np.float32),
                np.asarray(v_l, dtype=np.float32), np.asarray(d_l, dtype=np.float32),
            ), 0.0)
            self.assertTrue(np.isfinite(loss))

        # Discrete baseline on continuous plane
        d_agent = DiscreteDoubleDQN(cfg, 42, "cpu")
        d_replay = DiscreteReplay(64, 42, "cpu")
        for step in range(1, 13):
            a_xy, a_idx = d_agent.act(obs, step=step, explore=True)
            nobs, r, term, trunc, _ = env.step(a_xy)
            d_replay.add(obs, a_idx, r, nobs, term, trunc)
            obs = env.reset()[0] if (term or trunc) else nobs
        loss = d_agent.update(d_replay.sample(8))
        self.assertTrue(np.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
