import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch
from uav92.agents.dqn import DQN
from uav92.agents.double import DoubleDQN
from uav92.agents.dueling import DuelingDQN
from uav92.agents.ppo import PPO
from uav92.evaluate import evaluate
from uav92.maps import make_map
from uav92.training_config import TrainConfig
from uav92.train_ppo import train_ppo
from uav92.uav_env import UAVEnv


class TestInference(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_batch_matches_scalar_trajectories(self):
        maps = [make_map(s) for s in range(1000, 1005)]
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            for cls in (DQN, DoubleDQN, DuelingDQN, PPO):
                agent = cls(TrainConfig(), 42, device)
                for drone, radius in [('DJI M4E', 0), ('DJI M3E', 100)]:
                    snapshots = []
                    results = []
                    for size in (1, 3, 16):
                        tracks, reports = [], []
                        class TrackingEnv(UAVEnv):
                            def reset(self, *args, **kwargs):
                                self.actions = []
                                tracks.append(self.actions)
                                return super().reset(*args, **kwargs)
                            def step(self, action):
                                self.actions.append(int(action))
                                return super().step(action)
                        with patch('uav92.evaluate.UAVEnv', TrackingEnv):
                            result = evaluate(agent, maps, drone, radius, batch_size=size,
                                              report=lambda i, info, r: reports.append((i, info, r)))
                        snapshots.append((tracks, reports))
                        results.append(result)
                    with self.subTest(device=device, cls=cls, drone=drone):
                        self.assertEqual(snapshots[0], snapshots[1])
                        self.assertEqual(snapshots[0], snapshots[2])
                        self.assertEqual(results[0], results[1])
                        self.assertEqual(results[0], results[2])

    def test_ppo_rollout_updates_and_rng_match(self):
        cfg = replace(TrainConfig(), steps=16, eval_every=16, rollout_size=8,
                      mini_batch_size=4, target_every=8)
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            outputs = []
            for reference in (True, False):
                agent = PPO(cfg, 42, device)
                if reference:
                    agent.value = lambda obs: agent.sample(obs, False)[1]
                    agent.act = lambda obs, explore=False: agent.sample(obs, explore)[0]
                actor_calls = []
                handle = agent.actor.register_forward_hook(lambda *args: actor_calls.append(1))
                rows = []
                update = agent.update
                def capture(batch):
                    rows.extend(batch)
                    return update(batch)
                agent.update = capture
                state = train_ppo(UAVEnv(seed=42), agent, cfg, 42, lambda s: None)
                handle.remove()
                rng = torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()
                params = [p.detach().cpu().clone() for p in agent.params]
                outputs.append((rows, state, params, rng, len(actor_calls)))
            a, b = outputs
            for left, right in zip(a[0], b[0]):
                for lv, rv in zip(left, right):
                    np.testing.assert_array_equal(lv, rv)
            self.assertEqual(a[1]['step'], b[1]['step'])
            self.assertEqual(a[1]['updates'], b[1]['updates'])
            for left, right in zip(a[2], b[2]):
                self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(a[3], b[3]))
            self.assertEqual(a[4] - b[4], 16)

    def test_ppo_eval_uses_actor_only_and_ties(self):
        agent = PPO(TrainConfig(), 42)
        obs = UAVEnv(seed=42).reset()[0]
        expected = agent.sample(obs, False)[0]
        with patch.object(agent.critic, 'forward', side_effect=AssertionError('critic called')):
            self.assertEqual(agent.act(obs), expected)
            self.assertEqual(agent.act_batch([obs, obs]).tolist(), [expected, expected])
        for p in agent.actor.parameters():
            p.data.zero_()
        self.assertEqual(agent.act_batch([obs, obs]).tolist(), [0, 0])

    def test_invalid_batch_and_empty_maps(self):
        agent = DQN(TrainConfig(), 42)
        for size in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                evaluate(agent, [], batch_size=size)
        with self.assertRaises(ValueError):
            evaluate(agent, [])

    def test_different_episode_lengths_keep_report_order(self):
        from uav92.baselines import Greedy
        class BatchGreedy(Greedy):
            def act_batch(self, observations):
                return [self.act(obs) for obs in observations]
        from uav92.tests.test_episode import TARGETS
        maps = [TARGETS, make_map(1000), np.asarray(TARGETS)[:, ::-1]]
        records = []
        for size in (1, 3):
            reports = []
            stats = evaluate(BatchGreedy(), maps, batch_size=size,
                             report=lambda i, info, r: reports.append((i, info, r)))
            records.append((stats, reports))
        self.assertEqual(records[0], records[1])
        self.assertGreater(len(set(r[1]['steps'] for r in records[0][1])), 1)

