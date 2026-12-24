"""Contract examples on synthetic maps. No model, batch driver or sealed map."""
import unittest
from unittest.mock import patch

import numpy as np

from uav_cont.energy import flight_power_w, initial_energy
from v22_fog import FogConfig, FogEnv
from v22_fog.maps import MapRegistry
from v22_fog.polling import PollingState, in_lens
from v22_fog.reward import exploration_bonus, settle

HOVER = (0., 0.)
EAST = (1., 0.)


def fixture(nodes=(), *, far=3900., demand=5., audit=False, **kwargs):
    xy = np.full((20, 2), far, dtype=float)
    seconds = np.full(20, demand, dtype=float)
    for i, (x, y, need) in enumerate(nodes):
        xy[i], seconds[i] = (x, y), need
    env = FogEnv(FogConfig(mode="bilinear", **kwargs), audit=audit)
    with patch.object(MapRegistry, "load", return_value=(xy, seconds)):
        frame, info = env.reset(seed=100000)
    return env, frame, info


def cruise(env, distance=54.):
    # An already airborne UAV, next query at 100 m.
    env.pos[:] = (distance, 0.)
    env.vel[:] = (20., 0.)
    env.poll = PollingState(distance_m=distance, query_rem_s=0., q_start=None)


class PollTests(unittest.TestCase):
    def test_first_query_and_unknown_entry(self):
        env, obs, info = fixture([(605, 0, 3)])
        self.assertNotIn("audit_only", info)
        np.testing.assert_array_equal(obs.vec[78:85], [1, 1, 1, 0, 0, 0, 0])
        self.assertFalse(obs.cov40.any())
        np.testing.assert_array_equal(env.poll.q_start, [0, 0])
        frame, _, _, _, step = env.step(EAST)
        self.assertAlmostEqual(env.pos[0], 6.25)
        self.assertLess(605 - env.pos[0], 600)
        self.assertEqual(step["dt_query_s"], .5)
        self.assertEqual(step["dt_rx_s"], 0)
        self.assertFalse(env.discovered.any())
        self.assertTrue(frame.cov40.any())
        self.assertFalse(obs.cov40.any())  # retained observation is a snapshot
        self.assertEqual(frame.vec[79], 0)
        self.assertFalse(frame.vec[83:85].any())

    def test_two_circles_both_directions(self):
        start, end = np.array([1000., 1000.]), np.array([1010., 1000.])
        points = np.array([[1605, 1000], [405, 1000], [1600, 1000], [410, 1000]])
        self.assertTrue(np.linalg.norm(points[0] - end) <= 600)
        np.testing.assert_array_equal(in_lens(points, start, end, 600),
                                      [False, False, True, True])
        env, _, _ = fixture([(1605, 0, 3), (405, 0, 3)])
        cruise(env, 954.)
        env.poll.next_trigger_m = 1000.
        env.step(EAST)
        _, _, _, _, info = env.step(EAST)
        self.assertTrue(info["query_completed"])
        self.assertEqual(info["new_found"], 0)
        self.assertEqual(env.rx_s, 0.)

    def test_fold_hover_interpolation_and_exact_end(self):
        poll = PollingState(distance_m=95., query_rem_s=0., q_start=None)
        t = np.array([0., .5, 1., 2., 2.5])
        path = np.array([[0., 0], [3, 0], [0, 0], [0, 0], [0, 0]])
        window = poll.advance(t, path)
        self.assertAlmostEqual(window.start_s, 5/6)
        np.testing.assert_allclose(window.q_start, [1, 0])
        np.testing.assert_allclose(window.q_end, [0, 0])
        self.assertEqual(poll.distance_m, 101)
        self.assertEqual(poll.next_trigger_m, 200)
        env, _, _ = fixture()
        cruise(env, 50.)
        frame, _, _, _, info = env.step(EAST)
        self.assertEqual(info["dt_query_s"], 0.)
        np.testing.assert_array_equal(frame.vec[78:80], [1, 1])
        np.testing.assert_allclose(env.poll.q_start, [100., 0.])

    def test_cross_step_and_energy_conservation(self):
        env, _, _ = fixture([(200, 0, 5), (250, 0, 5)])
        env.discovered[:2] = True
        env.left_s[:2] = 5.
        cruise(env)
        first, _, _, _, a = env.step(EAST)
        self.assertFalse(a["query_completed"])
        self.assertAlmostEqual(a["dt_query_s"], .2)
        self.assertAlmostEqual(env.left_s[0], 2.7)
        np.testing.assert_allclose(first.vec[78:80], [.96, .6])
        np.testing.assert_allclose(first.vec[83:85], [-.4, 0])
        self.assertFalse(first.cov40.any())
        second, _, _, _, b = env.step(EAST)
        self.assertTrue(b["query_completed"])
        self.assertAlmostEqual(b["dt_query_s"], .3)
        self.assertAlmostEqual(env.query_s, .5)
        self.assertAlmostEqual(env.query_energy_j, .25)
        self.assertAlmostEqual(env.rx_s, 4.5)
        np.testing.assert_allclose(env.left_s[:2], [.5, 5])
        self.assertFalse(second.vec[83:85].any())
        self.assertTrue(second.cov40.any())
        for row in (a, b):
            self.assertLessEqual(row["dt_rx_s"] + row["dt_query_s"], 2.5 + 1e-9)
            self.assertAlmostEqual(row["step_energy_j"],
                                   2.5 * flight_power_w(env.spec, 20.) + 1.25)
        self.assertAlmostEqual(initial_energy(env.spec) - env.remaining,
                               a["step_energy_j"] + b["step_energy_j"])
        self.assertAlmostEqual(b["total_energy_j"] + env.remaining,
                               env.spec.task_available_energy_j)

    def test_partial_window_no_credit_on_timeout_or_exhaustion(self):
        for timeout in (True, False):
            env, _, _ = fixture([(150, 0, 2)])
            cruise(env)
            if timeout:
                env.steps = 599
            else:
                env.remaining = 1.
            obs, _, term, trunc, info = env.step(EAST)
            self.assertEqual((term, trunc, env.done), (not timeout, timeout, True))
            self.assertEqual(info["terminal"], -100)
            self.assertFalse(info["query_completed"])
            self.assertFalse(obs.cov40.any() or env.discovered.any())
            self.assertAlmostEqual(env.query_energy_j, .1)
            self.assertEqual(info["coverage_bonus"] + info["discovery_bonus"], 0.)
            self.assertAlmostEqual(obs.vec[79], .6)
            with self.assertRaises(RuntimeError):
                env.step(HOVER)

    def test_complete_window_at_horizon_still_counts(self):
        env, _, _ = fixture([(150., 0., 2.)])
        cruise(env, 60.)  # trigger at 2 s, answer exactly at the terminal frame
        env.steps = 599
        frame, _, term, trunc, info = env.step(EAST)
        self.assertEqual((term, trunc), (False, True))
        self.assertTrue(info["query_completed"])
        self.assertEqual(info["new_found"], 1)
        self.assertEqual(info["dt_rx_s"], 0.)
        self.assertEqual(info["discovery_bonus"], .4)
        self.assertTrue(frame.cov40.any())
        self.assertEqual(frame.vec[74], 0.)
        self.assertEqual(frame.vec[81], 1.)
        self.assertEqual(info["shaping"], 0.)

    def test_empty_reply_dedup_and_hover(self):
        env, _, _ = fixture()
        frame, _, _, _, a = env.step(HOVER)
        self.assertGreater(a["coverage_bonus"], 0)
        self.assertAlmostEqual(a["coverage_bonus"], 8 * frame.cov40.sum() / 160000)
        self.assertEqual(a["new_found"], 0)
        self.assertEqual(env.step(HOVER)[4]["dt_query_s"], 0)
        self.assertEqual(env.poll.distance_m, 0)
        # Revisit the same footprint after a closed loop.
        env.poll = PollingState(distance_m=100., next_trigger_m=200.)
        new_frame, _, _, _, b = env.step(HOVER)
        self.assertTrue(b["query_completed"])
        np.testing.assert_array_equal(new_frame.cov40, frame.cov40)
        self.assertEqual(b["new_cells"], 0)
        self.assertEqual(b["coverage_bonus"], 0)

    def test_last_query_paid_then_no_more_polling(self):
        env, _, _ = fixture([(50 + i, 0, 2) for i in range(17)]
                            + [(300, 0, 5), (320, 0, 5), (700, 0, 5)])
        env.discovered[:19] = True
        env.left_s[:17] = 0.
        env.left_s[17:19] = 5.
        env.rx_s = 34.
        env.ep_nf_r = 7.6
        cruise(env)
        env.step(EAST)
        obs, _, _, _, last = env.step(EAST)
        self.assertEqual((last["found_nodes"], last["collected_nodes"]), (20, 17))
        self.assertAlmostEqual(last["discovery_bonus"], .4)
        self.assertGreater(last["coverage_bonus"], 0)
        self.assertEqual(env.ep_nf_r, 8.)
        self.assertTrue(np.isinf(env.poll.next_trigger_m))
        np.testing.assert_array_equal(obs.vec[78:83], [0, 0, 0, 1, 0])
        _, _, _, _, later = env.step(EAST)  # crosses 200 m
        self.assertEqual(later["dt_query_s"], 0)
        self.assertAlmostEqual(later["dt_rx_s"], 2.5)
        self.assertEqual(later["collected_nodes"], 18)
        self.assertEqual(later["coverage_bonus"] + later["discovery_bonus"], 0)


class EnvironmentTests(unittest.TestCase):
    def test_counterfactual_hidden_world(self):
        nodes = [(100, 0, 5), (0, 200, 3)]
        a, a0, _ = fixture(nodes, audit=True)
        b, b0, _ = fixture(nodes, far=2800., demand=2., audit=True)
        np.testing.assert_array_equal(a0.vec, b0.vec)
        for tick in range(11):
            if tick == 10:
                a.steps = b.steps = 599
            # A fixed world-frame policy seeing only the frame.
            act_a, act_b = (1., float(a0.vec[65])), (1., float(b0.vec[65]))
            self.assertEqual(act_a, act_b)
            a0, ra, ta, ca, ia = a.step(act_a)
            b0, rb, tb, cb, ib = b.step(act_b)
            np.testing.assert_array_equal(a0.vec, b0.vec)
            np.testing.assert_array_equal(a0.cov40, b0.cov40)
            np.testing.assert_array_equal(a.left_s, b.left_s)
            self.assertEqual((ra, ta, ca), (rb, tb, cb))
            self.assertNotEqual(ia.pop("audit_only")["service_fraction"],
                                ib.pop("audit_only")["service_fraction"])
            self.assertNotIn("service_fraction", ia)
            self.assertEqual(ia, ib)
        self.assertEqual((ta, ca, ia["terminal"], ia["reason"]), (False, True, -100, "timeout"))

    def test_p0_extended_horizon(self):
        env, _, info = fixture(horizon=800)
        self.assertEqual(info["map_seed"], 100000)
        env.steps = 599
        frame, _, term, trunc, _ = env.step(HOVER)
        self.assertEqual((term, trunc, frame.vec[74]), (False, False, .25))
        env.steps = 799
        frame, _, term, trunc, _ = env.step(HOVER)
        self.assertEqual((term, trunc, frame.vec[74]), (False, True, 0))

    def test_srtf_pause_tie_and_independent_powers(self):
        env, _, _ = fixture([(300, 0, 5), (200, 0, 3), (100, 0, 3)],
                            query_w=.9, rx_w=.2)
        _, _, _, _, info = env.step(HOVER)
        np.testing.assert_allclose(env.left_s[:3], [5., 1., 3.])
        self.assertAlmostEqual(info["step_energy_j"], env.spec.hover_power_w * 2.5 + .85)
        env.step(HOVER)
        np.testing.assert_allclose(env.left_s[:3], [5., 0., 1.5])

    def test_world_action_step_start_goal_and_rewards(self):
        env, _, _ = fixture([(0, 100, 2), (300, 0, 5)])
        _, train, _, _, a = env.step(EAST)
        self.assertEqual(a["shaping"], 0.)
        self.assertEqual(a["collected_nodes"], 1)
        self.assertAlmostEqual(a["r_eval"], 20 - .001*a["step_energy_j"])
        self.assertAlmostEqual(train, .1*a["r_eval"] + 2.4 - .2
                               + a["coverage_bonus"] + .8)
        # Complete the old goal during the next step, then explore.
        env.step(HOVER)
        frame, train, _, _, b = env.step(EAST)
        self.assertEqual(frame.vec[80], 1)
        shaping = .2 * 6.25 / 50
        self.assertAlmostEqual(b["shaping"], shaping)
        self.assertAlmostEqual(b["r_eval"], 20 - .001*b["step_energy_j"] + shaping)
        self.assertAlmostEqual(train, .1*(20 - .001*b["step_energy_j"]) + 5.0*shaping + 1.2*2.5 - .2)
        env, _, _ = fixture([(0, 100, 5)])
        env.step(HOVER)
        env.step(EAST)
        np.testing.assert_allclose(env.pos, [6.25, 0.])

    def test_bonus_caps_and_wall(self):
        cfg = FogConfig(mode="zero")
        np.testing.assert_allclose(exploration_bonus(cfg, True, 160000, 20, 7.9, 7.8),
                                   [.1, .2])
        self.assertEqual(exploration_bonus(cfg, False, 100, 1, 0, 0), (0, 0))
        env, _, _ = fixture(use_explore_bonus=False)
        _, _, _, _, info = env.step((-1., 0.))
        self.assertTrue(info["hit_wall"])
        self.assertEqual(info["coverage_bonus"], 0)
        self.assertAlmostEqual(info["r_eval"], -.001 * info["step_energy_j"] - 2)
        self.assertEqual(env.poll.distance_m, 0.)

    def test_landing_before_timeout_and_no_reserve_spending(self):
        env, _, _ = fixture()
        landing = env.spec.landing_energy_j
        for left, bonus in ((0., 150.), (-1., -100.)):
            self.assertEqual(settle(landing + left, [20, 0], 20, 600, env.spec),
                             (left, True, False, bonus))
        self.assertEqual(settle(landing, [21, 0], 20, 600, env.spec),
                         (landing, False, True, -100.))
        self.assertEqual(settle(0., [0, 0], 19, 600, env.spec),
                         (0., True, False, -100.))
        self.assertEqual(env.spec.fixed_reserve_ratio, .2)

    def test_complete_episode_landing_cost_and_reset_isolation(self):
        env, _, _ = fixture([(30+i, 0., 2.) for i in range(20)], drone="DJI M4E")
        for _ in range(16):  # 40 s minus the first 0.5 s handshake
            _, _, term, trunc, _ = env.step(HOVER)
            self.assertFalse(term or trunc)
        self.assertAlmostEqual(env.rx_s, 39.5)
        final, _, term, trunc, info = env.step(HOVER)
        self.assertEqual((term, trunc, info["success"]), (True, False, True))
        self.assertEqual(info["collected_nodes"], 20)
        self.assertAlmostEqual(info["rx_s"], 40.)
        self.assertAlmostEqual(info["query_s"], .5)
        self.assertAlmostEqual(info["landing_energy_j"], env.spec.landing_energy_j)
        self.assertAlmostEqual(info["total_energy_j"] + env.remaining,
                               env.spec.task_available_energy_j)
        self.assertAlmostEqual(info["r_eval"], 170. - .001 * info["step_energy_j"])
        fresh, reset_info = env.reset(seed=100001)
        np.testing.assert_array_equal(final.vec[76:83], [1, 1, 0, 0, 0, 0, 1])
        self.assertTrue(final.cov40.any())
        self.assertFalse(fresh.cov40.any())
        self.assertEqual(reset_info["found_nodes"], 0)
        self.assertEqual(env.ep_cov_r + env.ep_nf_r, 0.)
