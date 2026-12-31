"""Unit tests for V2.2-E19 heading unlock and frozen E16 diagnosis."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import e16, e19, replay_checkpoint
from .e19 import H0, H1, H2
from .maps import MapRegistry
from .networks import Actor, weight_hash


class HeadingUnlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_freeze_integrity(self):
        spec = e19.frozen_config()
        self.assertEqual(spec["base"], "d2c3037")
        self.assertEqual(spec["rules"], [H0, H1, H2])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("freeze.txt", "plan.md", "config.yaml"):
                (root / name).write_bytes((e19.PLAN / name).read_bytes())
            self.assertEqual(e19.frozen_config(root), spec)
            (root / "plan.md").write_text("tampered", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                e19.frozen_config(root)

    def test_heading_rules_and_seam(self):
        self.assertEqual(e19.command_heading(math.pi, [0.0, 0.0]), math.pi)
        self.assertEqual(e19.command_heading(-math.pi, [0.0, 0.0]), -math.pi)
        # Zero terminal velocity: H0 locks, H1 and H2 advance by pi*a1.
        self.assertEqual(e19.step_heading(H0, 0.5, [0.0, -0.2], [0.0, 0.0]), 0.5)
        self.assertAlmostEqual(e19.step_heading(H1, 0.5, [0.0, -0.2], [0.0, 0.0]),
                               0.5 - 0.2 * math.pi)
        self.assertAlmostEqual(e19.step_heading(H2, 0.5, [0.0, -0.2], [0.0, 0.0]),
                               0.5 - 0.2 * math.pi)
        # Tangential wall velocity (vx > 0, vy == 0): H0 and H1 flatten to 0, H2 keeps command axis.
        self.assertEqual(e19.step_heading(H0, 0.5, [0.0, 0.1], [8.0, 0.0]), 0.0)
        self.assertEqual(e19.step_heading(H1, 0.5, [0.0, 0.1], [8.0, 0.0]), 0.0)
        self.assertAlmostEqual(e19.step_heading(H2, 0.5, [0.0, 0.1], [8.0, 0.0]),
                               0.5 + 0.1 * math.pi)
        with self.assertRaises(ValueError):
            e19.step_heading("bad", 0.0, [0.0, 0.0], [0.0, 0.0])

    def test_dynamics_equivalence_and_escape_probes(self):
        motion = e19.dynamics()
        for rule in (H0, H1, H2):
            self.assertEqual(motion[rule]["steps"], 1064)
            self.assertEqual(motion[rule]["walls"], 8)
            self.assertLessEqual(max(motion[rule]["max_abs"].values()), 1e-8)
            self.assertAlmostEqual(motion[rule]["peak_mps"], 20.0)
            self.assertAlmostEqual(motion[rule]["peak_mps2"], 2.0)
        probes = e19.escape_probes()
        self.assertFalse(probes["corner_cw"][H0]["escaped_interior"])
        self.assertTrue(probes["corner_cw"][H1]["escaped_interior"])
        self.assertTrue(probes["corner_cw"][H2]["escaped_interior"])
        self.assertFalse(probes["north_wall_ccw"][H0]["escaped_north"])
        self.assertFalse(probes["north_wall_ccw"][H1]["escaped_north"])
        self.assertTrue(probes["north_wall_ccw"][H2]["escaped_interior"])

    def test_rule_rollout_and_cli_staging(self):
        jobs, _ = e16.plan()
        job = jobs[e16.KEY]
        actor = Actor(job.cfg, job.algo).cpu().eval()
        with torch.no_grad():
            for p in actor.parameters():
                p.zero_()
        sha = weight_hash(actor)
        maps = e19.e13._Maps(MapRegistry())
        seeds = [23000, 23001]
        for s in seeds:
            maps.load(s, "dev")
        hashes = {s: tuple(maps.manifest[s]) for s in seeds}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ck = root / "ck"
            ck.mkdir()
            fake_records = []
            original_step = e19.e13.FogEnv.step

            def quick_end(env, action):
                if env.steps >= 2:
                    env.remaining = 1.0
                return original_step(env, action)

            with patch.object(e19.e13.FogEnv, "step", quick_end):
                ref_res, _ = e19.rollout_rule(actor, hashes, H0, seeds=seeds)
                for step in (40000, 80000, 160000):
                    replay_checkpoint.save(
                        ck,
                        job.identity(),
                        dict(steps=step, actor=actor.state_dict(), metrics=ref_res["metrics"],
                             actor_sha256=sha, map_hashes=hashes),
                        name=f"{step}.pt",
                    )
                    fake_records.append(dict(steps=step, actor_sha256=sha,
                                             metrics=ref_res["metrics"], gates=ref_res["gates"]))
                report = root / "report.md"
                report.write_text(e19.PENDING, encoding="utf8")
                out = root / "results"

            # Re-run cleanly with non-recursive wrapper on 2 maps.
            real_rollout = e19.rollout_rule
            with (patch.object(e19.e13.FogEnv, "step", quick_end),
                  patch.object(e19, "PLAN", root),
                  patch.object(e19, "e16_inputs", return_value=(job, fake_records)),
                  patch.object(e19, "rollout_rule",
                               side_effect=lambda m, h, r: real_rollout(m, h, r, seeds=seeds))):
                e19.main(["--ckpt-dir", str(ck), "--out", str(out)])
            summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
            self.assertTrue(summary["gate_e20"]["pass"])
            self.assertEqual(summary["gate_e20"]["selected_rule"], H2)
            with (out / "metrics.csv").open(encoding="utf8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 9)
            with (out / "maps.csv").open(encoding="utf8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 18)
            self.assertNotIn(e19.PENDING, report.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
