import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from uav92.agents.dqn import DQN
from uav92.agents.double import DoubleDQN
from uav92.agents.dueling import DuelingDQN
from uav92.agents.ppo import PPO
from uav92.checkpoint import save, load
from uav92.training_config import TrainConfig
from uav92.uav_env import UAVEnv


Q_AGENTS = (DQN, DoubleDQN, DuelingDQN)


class Unified66(unittest.TestCase):
    def test_order_ties_and_return(self):
        env = UAVEnv()
        targets = np.array([(15, 15), (8, 10), (10, 12)] + [(30, i) for i in range(17)])
        env.reset(targets=targets)
        env.pos = (10, 10)
        obs = env.obs()
        self.assertEqual(obs.shape, (66,))
        np.testing.assert_allclose(obs[4:8] * 80, [-2, 0, 0, 2])
        np.testing.assert_array_equal(obs[-2:], [-1, 0])
        env.mask[1] = 0
        obs = env.obs()
        np.testing.assert_array_equal(obs[-2:], [0, 1])
        self.assertEqual(obs[63], 0)
        np.testing.assert_array_equal(env.targets, targets)
        env.mask[:] = 0
        np.testing.assert_array_equal(env.obs()[4:64], 0)
        np.testing.assert_array_equal(env.obs()[-2:], [-1, -1])
        env.pos = (0, 0)
        np.testing.assert_array_equal(env.obs()[-2:], [0, 0])

    def test_input_to_first_linear(self):
        raw = torch.arange(1, 133, dtype=torch.float32).reshape(2, 66)
        original = raw.clone()
        expected = raw.clone()
        expected[:, 4:64] /= np.sqrt(20.0)
        for cls in (*Q_AGENTS, PPO):
            agent = cls(TrainConfig(), 42)
            nets = (agent.actor, agent.critic) if cls is PPO else (agent.online, agent.target)
            for net in nets:
                layer = next(m for m in net.modules() if isinstance(m, torch.nn.Linear))
                seen = []
                handle = layer.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
                net(raw)
                net(raw[0])
                handle.remove()
                torch.testing.assert_close(seen[0], expected)
                torch.testing.assert_close(seen[1], expected[0])
                torch.testing.assert_close(raw, original)

    def test_resume_mid_block(self):
        for cls in Q_AGENTS:
            env = UAVEnv()
            env.reset(seed=42)
            env.pos = (40, 40)
            agent = cls(TrainConfig(), 42)
            for i in range(3):
                action = agent.act(env.obs(), True, i)
                env.step(action)
            self.assertEqual(agent.left, 5)
            agent.act_batch([env.obs()])
            self.assertEqual(agent.left, 5)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'latest.pt'
                save(path, env, agent, dict(obs=env.obs(), step=3, updates=0), {})
                other = cls(TrainConfig(), 99)
                restored = load(path, UAVEnv(), other, {})
                self.assertEqual(other.left, 5)
                for i in range(3, 8):
                    self.assertEqual(other.act(restored['obs'], True, i), action)
                self.assertEqual(other.left, 0)

    def test_ppo_samples_policy(self):
        agent = PPO(TrainConfig(), 42)
        obs = UAVEnv().reset()[0]
        with patch('torch.distributions.Categorical.sample', return_value=torch.tensor([2])) as sample:
            self.assertEqual(agent.act(obs, explore=True), 2)
            sample.assert_called_once()
