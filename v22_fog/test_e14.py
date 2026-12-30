"""CPU-only E14 tests. One open map, temporary actor, no optimizer or cloud weights."""
import csv
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import e13, e14, replay_checkpoint
from .maps import MapRegistry
from .networks import Actor, weight_hash


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_freeze(self):
        spec = e14.frozen_config()
        self.assertEqual(spec["base"], "2ac9fa0")
        self.assertEqual(spec["steps"], [40000, 80000, 160000])
        self.assertEqual(spec["dev"], [23000, 23049])
        self.assertEqual(spec["decoders"], ["polar", "world", "abs", "relu"])
        self.assertEqual(e14.inputs()[0].identity(), e13.E13Job().identity())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            names = ("plan.md", "config.yaml", "freeze.txt")
            for name in names:
                (folder / name).write_bytes((e14.PLAN / name).read_bytes())
            for name in names:
                path = folder / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "freeze mismatch"):
                    e14.frozen_config(folder)
                path.write_bytes(original)

    def test_failed_cli_keeps_report_pending(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = folder / "report.md"
            report.write_text(e14.PENDING, encoding="utf8")
            out = folder / "results"
            with patch.object(e14, "PLAN", folder), self.assertRaises(FileNotFoundError):
                e14.main(["--ckpt-dir", tmp, "--out", str(out)])
            self.assertFalse(out.exists())
            self.assertEqual(report.read_text(encoding="utf8"), e14.PENDING)

    def test_one_dev_actor_and_output(self):
        job, records = e14.inputs()
        with TemporaryDirectory() as tmp, replay_checkpoint.isolated_rng():
            folder = Path(tmp)
            model = Actor(job.cfg, "PPO").requires_grad_(False)
            for p in model.parameters():
                p.zero_()
            maps = e13._Maps(MapRegistry())
            maps.load(23000, "dev")
            hashes = maps.manifest[23000]
            self.assertEqual(hashes.combined,
                             "7ba159a0597e16ba40dffe1e19dbdfe3de145ca33d30c04f01d4bf10fa16e7fe")
            record = dict(records[0], actor_sha256=weight_hash(model))
            packet = dict(steps=40000, actor=model.state_dict(), actor_sha256=weight_hash(model),
                          map_hashes={23000: tuple(hashes)})
            replay_checkpoint.save(folder, job.identity(), packet, "40000.pt")
            # A valid self-signed mock must not pass as the archived E13 actor.
            with self.assertRaisesRegex(ValueError, "actor_sha256"):
                e14.load_actor(folder, job, records[0])
            forged = dict(packet, actor_sha256=records[0]["actor_sha256"])
            with patch.object(replay_checkpoint, "read_file", return_value=forged), \
                    self.assertRaisesRegex(ValueError, "invalid actor weights"):
                e14.load_actor(folder, job, records[0])
            actor, _ = e14.load_actor(folder, job, record)
            self.assertFalse(actor.training)
            with self.assertRaisesRegex(ValueError, "map mismatch"):
                e14.rollout(actor, {23000: ("bad",)*3}, [23000])
            original = e14.rollout

            def one(model, manifest):
                return original(model, manifest, [23000])

            out = folder / "results"
            out.mkdir()
            with patch.object(e14, "inputs", return_value=(job, [record])), \
                    patch.object(e14, "rollout", side_effect=one):
                rows = e14.diagnose(folder, out)
            row, = rows
            self.assertEqual(row["steps"], 600)
            self.assertEqual(row["pinned_steps"], 120)
            self.assertEqual(row["end_corner_maps"], 1)
            self.assertEqual(row["heading_hold_steps"], row["zero_steps"])
            self.assertEqual(row["pinned_polar_out_rate"], 1.)
            self.assertEqual(row["pinned_world_out_rate"], 0.)
            self.assertEqual(row["pinned_abs_out_rate"], 0.)
            self.assertEqual(row["world_slow_rate"], 1.)
            self.assertEqual(row["speed_mps_p50"], 10.)
            self.assertEqual(row["near_raw_rate"], 1.)
            self.assertIsNone(row["interior_polar_out_rate"])
            self.assertEqual(json.loads((out / "summary.json").read_bytes())["evaluations"], rows)
            for name in ("metrics.csv", "maps.csv"):
                with (out / name).open(encoding="utf8") as f:
                    item, = csv.DictReader(f)
                    self.assertEqual(item["checkpoint"], "40000")
            with gzip.open(out / "steps.csv.gz", "rt", encoding="utf8") as f:
                steps = list(csv.DictReader(f))
            self.assertEqual(len(steps), 600)
            self.assertEqual(float(steps[0]["x"]), 6.25)
            self.assertEqual(float(steps[-1]["x"]), 4000.)
            self.assertEqual(steps[-1]["pinned"], "True")
            self.assertIn("外向率", e14.measured([row]*3))

    def test_edge_exit_and_targets(self):
        d = np.zeros(5, dtype=e14.TRACE)
        d["x"] = [10, 0, 0, 10, 4000]
        d["y"] = 100
        d["hit_wall"][2] = True
        b = e14.boundary(d)
        self.assertEqual((b["first_edge"], b["first_hit"], b["first_return"]), (2, 3, 2))
        self.assertTrue(b["left_after_dwell"])
        self.assertFalse(b["end_corner"])
        d = d[:2]
        d["x_pre"] = [0, 3999]
        d["y_pre"] = 100
        d["a0"] = [-1., 0.]
        d["speed_mps"] = [0., 10.]
        d["heading_pre"] = [math.pi, 0.]
        out = {}
        e14.counterfactual(out, d)
        self.assertEqual(out["boundary_abs_out_rate"], 1.)
        self.assertEqual(out["boundary_relu_out_rate"], 0.)
        self.assertEqual(out["boundary_polar_out_rate"], 0.)
        self.assertEqual(out["boundary_world_out_rate"], 1.)
        self.assertEqual(out["interior_polar_out_rate"], 1.)
        self.assertIsNone(out["pinned_polar_minus_world"])

    def test_heading_wrap_and_rest(self):
        d = np.zeros(2, dtype=e14.TRACE)
        d["heading_pre"] = [math.pi, math.pi]
        d["heading"] = [math.pi, -math.pi]
        d["vx"] = [1e-8, -1.]
        d["vy"][1] = -0.
        d["turn_rad"] = [1., 0.]
        out = {}
        e14.heading_stats(out, d)
        self.assertEqual(out["heading_hold_steps"], 1)
        self.assertEqual(out["zero_turn_rate"], 1.)
        self.assertAlmostEqual(out["heading_pre_velocity_rad_mean"], 0.)


if __name__ == "__main__":
    unittest.main()
