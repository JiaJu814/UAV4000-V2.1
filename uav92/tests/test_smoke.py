import json
import tempfile
import torch
from pathlib import Path
from unittest import TestCase

from uav92.train_eval import execute, ALGORITHMS
from uav92.training_config import TrainConfig


class TestSmoke(TestCase):
    def test_smoke(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cfg = TrainConfig(
                steps=16,
                eval_every=8,
                rollout_size=8,
                mini_batch_size=4,
                batch_size=4,
                buffer_size=12,
                warmup=4,
                target_every=8,
            )
            from uav92.maps import make_map
            maps = [make_map(8000)]
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                for algo in ALGORITHMS:
                    job = ("DJI M4E", 0, algo, 42)
                    run = execute(job, tmp_path, cfg=cfg, maps=maps)
                    eval_latest = json.loads((run / "eval_latest.json").read_text())
                    expected_updates = 0 if algo == "Greedy" else (20 if algo == "PPO" else 3)
                    self.assertEqual(eval_latest["updates"], expected_updates)
                    if algo != "Greedy":
                        run2 = execute(job, tmp_path, cfg=cfg, maps=maps, resume=run / "latest.pt")
                        eval_latest2 = json.loads((run2 / "eval_latest.json").read_text())
                        self.assertEqual(eval_latest, eval_latest2)
        finally:
            torch.set_num_threads(old_threads)
