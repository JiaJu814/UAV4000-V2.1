import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from uav92.checkpoint import save
from uav92.uav_env import UAVEnv
from uav92.agents.dqn import DQN
from uav92.training_config import TrainConfig


class TestCheckpointRetry(unittest.TestCase):
    def test_transient_lock_retries_and_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'latest.pt'
            env = UAVEnv(seed=42)
            obs, _ = env.reset()
            agent = DQN(TrainConfig(), 42)
            replace = os.replace
            calls = []
            def locked(source, target):
                calls.append(1)
                if len(calls) < 3:
                    raise PermissionError('simulated Windows lock')
                return replace(source, target)
            with patch('uav92.checkpoint.os.replace', side_effect=locked), patch('uav92.checkpoint.time.sleep'):
                save(path, env, agent, dict(obs=obs, step=10, updates=1), {})
            self.assertEqual(len(calls), 3)
            self.assertEqual(torch.load(path, weights_only=True)['state']['step'], 10)

    def test_persistent_lock_keeps_previous_and_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'latest.pt'
            path.write_bytes(b'previous')
            env = UAVEnv(seed=42)
            obs, _ = env.reset()
            agent = DQN(TrainConfig(), 42)
            with patch('uav92.checkpoint.os.replace', side_effect=PermissionError('lock')), patch('uav92.checkpoint.time.sleep'):
                with self.assertRaises(PermissionError):
                    save(path, env, agent, dict(obs=obs, step=10, updates=1), {})
            self.assertEqual(path.read_bytes(), b'previous')
            self.assertEqual(len(list(Path(directory).glob('tmp*'))), 1)

