"""Target-machine checks. Do not launch a formal queue."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


from uav_runtime.runner import expected_updates
from .__main__ import CHECKS, main
from .batched import training_plan, train_batched, TrainingOutput
from .checkpoint import sha
from .policies import policy


class TrainingEntryTests(unittest.TestCase):
    def test_defaults_and_budget(self):
        for algo, lanes, updates in [("PPO", 16, 8000), ("SAC", 8, 75000)]:
            argv = ["v21_final", "train", "--algo", algo, "--drone", "M4E",
                    "--radius", "75", "--seed", "44", "--out", "unused"]
            with self.subTest(algo=algo), patch.object(sys, "argv", argv), patch("v21_final.batched.run_job") as call:
                main()
                job, cfg, *_ = call.call_args.args
                self.assertEqual((job["device"], job["lanes"]), ("cuda", lanes))
                self.assertEqual((job["drone"], job["radius_m"], job["seed"]), ("M4E", 75, 44))
                self.assertEqual(job["checks"], [40000, 80000, 160000])
                self.assertEqual(expected_updates(cfg.steps, algo, cfg), updates)

    def test_cuda_unavailable_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as root, patch("torch.cuda.is_available", return_value=False):
            folder = Path(root) / "unavailable"
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                train_batched(folder, "PPO", "M3E", 40, 42, CHECKS)
            self.assertFalse(folder.exists())

    def test_resume_and_inference(self):
        # Two short validation points and one development map in this fixture only.
        for algo in ("PPO", "SAC"):
            with self.subTest(algo=algo), tempfile.TemporaryDirectory() as root, \
                    patch("v21_final.batched.DEV_MAPS", range(3000, 3001)):
                first, second = Path(root) / "first", Path(root) / "second"
                checks = [2000, 4000] if algo == "PPO" else [6000, 12000]
                inputs = (algo, "M3E", 40, 42, checks)
                original = TrainingOutput.validate

                def pause_after_validation(output, step, agent):
                    result = original(output, step, agent)
                    (output.folder / "pause.flag").touch()
                    return result

                with patch.object(TrainingOutput, "validate", pause_after_validation):
                    train_batched(first, *inputs, device="cpu")
                self.assertFalse((first / "final.pt").exists())
                self.assertTrue((first / "resume.pt").is_file())
                with self.assertRaisesRegex(ValueError, "differ"):
                    train_batched(second, *inputs, device="cpu", lanes=1, from_run=first)
                self.assertFalse(second.exists())
                train_batched(second, *inputs, device="cpu", from_run=first)
                meta = json.loads((second / "manifest.json").read_text())
                self.assertEqual(meta["start_step"], checks[0])
                selection = json.loads((second / "selection.json").read_text())
                self.assertEqual([r["k"] for r in selection["curves"]], checks)
                self.assertEqual(sha(second / "best.pt"), selection["sha256"])
                self.assertEqual(sha(second / "final.pt"), sha(second / f"{checks[-1]}.pt"))
                for filename in (f"{checks[0]}.pt", "best.pt", "final.pt"):
                    self.assertTrue(callable(policy(algo, second / filename, 40, 42)))

    def test_cpu_single_lane_override(self):
        job, _ = training_plan("SAC", "M3E", 40, 42, CHECKS, "cpu", 1)
        self.assertEqual(job["task"], "v21_train_frame_dense")
        self.assertEqual((job["device"], job["lanes"]), ("cpu", 1))
