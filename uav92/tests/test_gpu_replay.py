import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from uav92.agents.dqn import DQN
from uav92.agents.replay import GPUReplay, Replay
from uav92.checkpoint import load, save
from uav92.training_config import TrainConfig
from uav92.uav_env import UAVEnv


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
class TestGPUReplay(unittest.TestCase):
    def test_wrap_and_resume(self):
        cfg = TrainConfig(batch_size=1024)
        agent = DQN(cfg, 42, "cuda")
        env = UAVEnv()
        obs = env.reset(seed=42)[0]
        cpu, gpu = Replay(1100, 42), GPUReplay(1100, 42, "cuda")
        for i in range(1200):
            transition = (obs + i, i % 4, i / 7, obs - i, i % 9 == 0, i % 7 == 0)
            cpu.add(*transition)
            gpu.add(*transition)
        gpu.sample(1024)
        cpu.sample(1024)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            save(path, env, agent, dict(obs=obs, step=1200, updates=0, replay=gpu), {})
            restored = load(path, env, agent, {})["replay"]
        self.assertEqual(restored.pos, cpu.pos)
        batch = restored.sample(1024)
        for actual, expected in zip(batch, cpu.sample(1024)):
            self.assertTrue(actual.is_cuda)
            np.testing.assert_array_equal(actual.cpu().numpy(), expected.astype(actual.cpu().numpy().dtype))
        self.assertTrue(np.isfinite(agent.update(batch)))
