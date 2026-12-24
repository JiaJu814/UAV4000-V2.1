import math
import unittest
from unittest.mock import patch

import torch

from v22_fog import Actor, Critic, FogConfig, MODES
from v22_fog.learners import PPO, SAC, expected_updates, gae
from v22_fog.networks import channel_input, weight_hash
from v22_fog.runner import Job, evaluation_due, main_jobs, selection_key, tier1_jobs

CFG = FogConfig("bilinear")


class Networks(unittest.TestCase):
    def test_axes_scaling_and_world_output(self):
        actor = Actor(CFG, "PPO")
        vec = torch.ones(2, 3, 85)
        cov = torch.ones(2, 3, 40, 40, dtype=torch.uint8)
        seen = []
        hook = actor.encoder.mlp[0].register_forward_pre_hook(
            lambda module, args: seen.append(args[0].clone()))
        action = actor(vec, cov)
        hook.remove()
        self.assertEqual(action.shape, (2, 3, 2))
        self.assertEqual(len(seen), 1)
        expected = vec.flatten(0, 1).clone()
        expected[:, 4:64] /= math.sqrt(20)
        torch.testing.assert_close(expected, seen[0])
        self.assertTrue((vec == 1).all())
        self.assertEqual(actor(vec[0, 0], cov[0, 0]).shape, (2,))
        self.assertEqual(Critic(CFG)(vec, cov).shape, (2, 3))
        q = Critic(CFG, q=True)
        self.assertEqual(q.encoder.fusion[0].in_features, 194)
        self.assertEqual(q(vec, cov, action).shape, (2, 3))
        with torch.no_grad():
            actor.mean.weight.zero_()
            actor.mean.bias.copy_(torch.tensor([1., 0.]))
            vec[..., 64:66] = torch.tensor([0., 1.])
        torch.testing.assert_close(actor(vec, cov), torch.tensor([1., 0.]).tanh().expand_as(action))

    def test_hash_all_subnets_and_no_sharing(self):
        for factory, names in ((PPO, ("actor", "critic")),
                               (SAC, ("actor", "q1", "q2", "target1", "target2"))):
            hashes = []
            for mode in MODES:
                with patch("v22_fog.learners.Replay"):
                    agent = factory(FogConfig(mode), 42)
                parts = [getattr(agent, name) for name in names]
                ptrs = [p.data_ptr() for net in parts for p in net.parameters()]
                self.assertEqual(len(set(ptrs)), len(ptrs))
                hashes.append(tuple(map(weight_hash, parts)))
                if factory is SAC:
                    self.assertEqual(hashes[-1][1:3], hashes[-1][3:5])
            self.assertEqual(len(set(hashes)), 1)

    def test_gradient_shuffle_and_distributions(self):
        torch.manual_seed(0)
        vec = torch.zeros(2, 85)
        vec[1, 0] = .9
        cov = torch.randint(0, 101, (2, 40, 40), dtype=torch.uint8)
        original = channel_input(vec, cov, CFG)
        shuffled = channel_input(vec, cov, CFG, "shuffle")
        torch.testing.assert_close(shuffled[:, 1], original[:, 1].flip(0))
        torch.testing.assert_close(shuffled[:, 0], original[:, 0])
        self.assertFalse(channel_input(vec, cov, CFG, "zero")[:, 1].any())
        for algo in ("PPO", "SAC"):
            actor = Actor(CFG, algo)
            dist = actor.dist(vec, cov)
            if algo == "PPO":
                torch.testing.assert_close(dist.scale, torch.full((2, 2), math.exp(-1.2)))
            else:
                self.assertTrue(actor.log_std.weight.count_nonzero().item())
                h = actor.encoder(vec, cov)
                expected_scale = actor.log_std(h).clamp(*CFG.network.sac_clamp).exp()
                torch.testing.assert_close(dist.scale, expected_scale)
            action, lp = actor.sample(vec, cov)
            if algo == "PPO":
                expected = dist.log_prob(action)
            else:
                expected = dist.log_prob(action.atanh()) - torch.log1p(-action.square())
            torch.testing.assert_close(lp, expected.sum(-1), atol=1e-5, rtol=1e-5)
            lp.sum().backward()
            grad = actor.encoder.cnn[0].weight.grad
            self.assertAlmostEqual(actor.encoder.gradient_ratio(),
                                   (grad[:, 1].norm()/grad[:, 0].norm()).item(), places=5)


class Schedule(unittest.TestCase):
    def test_lane_masks_and_bootstrap(self):
        rewards = torch.tensor([[1., 2.], [50., 4.]])
        values = torch.tensor([[3., 1.], [7., 2.]])
        dones = torch.tensor([[True, False], [False, True]])
        adv, ret = gae(rewards, values, dones, torch.tensor([10., 999.]))
        torch.testing.assert_close(ret, torch.tensor([[1., 2. + .99*2 + .99*.95*2], [59.9, 4.]]))
        torch.testing.assert_close(ret, adv + values)

    def test_global_counts(self):
        self.assertEqual(expected_updates(1999, "PPO"), 0)
        self.assertEqual(expected_updates(2000, "PPO"), 100)
        self.assertEqual(expected_updates(160000, "PPO"), 8000)
        self.assertEqual(expected_updates(10000, "SAC"), 0)
        self.assertEqual(expected_updates(10001, "SAC"), 0)
        self.assertEqual(expected_updates(10008, "SAC"), 4)
        self.assertEqual(expected_updates(160000, "SAC"), 75000)
        self.assertEqual((Job(CFG).lanes, Job(CFG, "SAC").lanes), (16, 8))

    def test_matrix_and_checkpoints(self):
        self.assertEqual(len(tier1_jobs()), 9)
        self.assertEqual(len(main_jobs("bilinear")), 24)
        job = Job(CFG)
        self.assertEqual([n for n in range(0, 160001, 16) if evaluation_due(job, n)],
                         [40000, 80000, 160000])
        records = [dict(steps=k, metrics=dict(win=w, full=f)) for k, w, f in
                   [(40000, .5, .7), (80000, .5, .7), (160000, .4, .9)]]
        self.assertEqual(max(records, key=selection_key)["steps"], 80000)
        with self.assertRaises(ValueError):
            Job(FogConfig("zero", horizon=800))

    def test_quick_and_benchmark_have_separate_schedules(self):
        quick, smoke = Job(CFG, quick=True), Job(CFG, smoke=True)
        self.assertEqual(quick.budget, smoke.budget)
        self.assertNotEqual(quick.identity(), smoke.identity())
        for job, expected in ((quick, [12000]), (smoke, [])):
            self.assertEqual([n for n in range(0, 160001, 16) if evaluation_due(job, n)],
                             expected)
        with self.assertRaises(ValueError):
            Job(CFG, quick=True, smoke=True)
