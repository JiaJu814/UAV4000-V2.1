"""Small CPU fixtures only. Never use the E14 archive or write the project report."""
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import e12, e18
from .e18 import M0, M1, M2


class DecoderTests(unittest.TestCase):
    def test_frozen_inputs(self):
        spec = e18.frozen_config()
        self.assertEqual(spec["base"], "73359fd")
        self.assertEqual(spec["decoders"], ["M0_E12", "M1_relu", "M2_abs"])
        self.assertEqual(spec["steps_sha256"],
                         "0def41141a8674da2ac1f21b3a1726bab53831a95a9814da67ef9d54f0dbaa9e")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("freeze.txt", "plan.md", "config.yaml"):
                (root / name).write_bytes((e18.PLAN / name).read_bytes())
            (root / "plan.md").write_text("changed", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                e18.frozen_config(root)

    def test_radius_and_axes(self):
        a = np.array([[-1., 0.], [-.5, .5], [0., 1.], [.5, -.5], [1., -1.]])
        for arm, expected in [(M0, [0, 5, 10, 15, 20]), (M1, [0, 0, 0, 10, 20]),
                              (M2, [20, 10, 0, 10, 20])]:
            speed, target = e18.decode(arm, a)
            np.testing.assert_array_equal(speed, expected)
            np.testing.assert_array_equal(target, np.array([[1, 0], [0, 1], [-1, 0],
                                                           [0, -1], [-1, 0]]) * speed[:, None])
            self.assertEqual(e18.reachability(arm)["range_mps"], [0, 20])
        headings = np.linspace(-math.pi, math.pi, len(a))
        np.testing.assert_allclose(e18.decode(M0, a, headings)[1],
                                   [e12.polar_target(x, h) for x, h in zip(a, headings)],
                                   atol=1e-12, rtol=0)
        for action, h in [([np.nan, 0], 0), ([1, 0], math.inf), ([1], 0)]:
            with self.assertRaises(ValueError):
                e18.decode(M1, action, h)

    def test_tiny_commands_hold_heading(self):
        for arm in (M0, M1, M2):
            for r in (0., 1e-12):
                u = 2*r-1 if arm == M0 else r
                _, target = e18.decode(arm, [u, 1.], math.pi/2)
                (pos, vel), hit, _ = e12.motion(np.ones(2), np.zeros(2), target/20)
                self.assertFalse(hit)
                self.assertTrue(np.isfinite([pos, vel]).all())
                self.assertEqual(e12.next_heading(math.pi/2, vel), math.pi/2)
        self.assertEqual(e12.next_heading(0., (0., 1e-8)), 0.)
        self.assertEqual(e12.next_heading(0., (0., 2e-8)), math.pi/2)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "steps.csv.gz"
        self.report = self.root / "report.md"
        self.report.write_text(e18.PENDING, encoding="utf8")
        self.out = self.root / "results"
        self.args = ["--steps", str(self.path), "--out", str(self.out)]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        # Last checkpoint deliberately has no pinned steps. Include an edge tie,
        # a tangent, an interior point, and both inclusive rate thresholds.
        with gzip.open(self.path, "wt", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(e18.FIELDS)
            for cp in (40000, 80000, 160000):
                pin = cp != 160000
                writer.writerows([
                    (cp, 23000, 1, -.5, 0, 0, 4000, 1000, True, pin, 1),
                    (cp, 23000, 2, .01, 0, math.pi/2, 0, 4000, True, pin, 1),
                    (cp, 23000, 3, .0005, .5, 0, 4000, 2000, False, False, 2),
                    (cp, 23000, 4, 0, 1, 0, 100, 2000, False, False, 2),
                ])
        for mock in (patch.object(e18, "PLAN", self.root),
                     patch.dict(e18.P, dev=[23000, 23000], steps_per_map=4, samples=4,
                                pinned_steps=[2, 2, 0],
                                steps_sha256=sha256(self.path.read_bytes()).hexdigest())):
            mock.start()
            self.addCleanup(mock.stop)

    def test_stats_without_motion(self):
        with patch.object(e12, "motion", side_effect=AssertionError("replay advanced")):
            rows = e18.replay(self.path)
        self.assertEqual(len(rows), 9)
        base, relu, absolute = rows[:3]
        self.assertEqual([r["decoder"] for r in rows[:3]], [M0, M1, M2])
        self.assertEqual(base["out_rate"], .75)
        self.assertAlmostEqual(base["pinned_speed_mps_mean"], 7.55)
        self.assertEqual(relu["zero_rate"], .75)
        self.assertEqual(relu["slow_rate"], 1.)
        self.assertAlmostEqual(relu["speed_mps_p50"], .005)
        self.assertAlmostEqual(relu["speed_mps_p95"], .1715)
        self.assertEqual(relu["pinned_zero_rate"], .5)
        self.assertEqual(relu["pinned_slow_rate"], 1.)
        self.assertAlmostEqual(relu["pinned_speed_mps_p50"], .1)
        self.assertAlmostEqual(relu["delta_pinned_speed_mps_mean"], -7.45)
        self.assertEqual(relu["delta_pinned_out_rate"], -.5)
        self.assertEqual(absolute["out_rate"], .5)
        self.assertEqual(absolute["pinned_out_rate"], 1.)
        self.assertEqual(absolute["pinned_slow_rate"], .5)
        self.assertIsNone(rows[-1]["delta_pinned_out_rate"])

    def test_bad_archive_never_publishes(self):
        with self.path.open("ab") as stream:
            stream.write(b"!")
        with patch.object(e18, "dynamics") as motion, self.assertRaisesRegex(ValueError, "SHA-256"):
            e18.main(self.args)
        motion.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertEqual(self.report.read_text(encoding="utf8"), e18.PENDING)

    def test_incomplete_archive(self):
        with patch.dict(e18.P, steps_per_map=5):
            with self.assertRaisesRegex(ValueError, "unordered"):
                e18.replay(self.path)

    def test_synthetic_cli_and_equivalence(self):
        raw = torch.tensor([[-2., 0.], [-.5, 0.], [0., 0.], [1.5, 0.]])
        with patch.object(e12, "policy_checks", return_value=({}, raw)) as samples:
            e18.main(self.args)
        samples.assert_called_once_with()
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf8"))
        for arm in (M0, M1, M2):
            result = summary["dynamics"][arm]
            self.assertEqual(result["steps"], 1064)
            self.assertGreaterEqual(result["walls"], 8)
            self.assertLessEqual(max(result["max_abs"].values()), 1e-8)
            self.assertAlmostEqual(result["peak_mps"], 20.)
            self.assertAlmostEqual(result["peak_mps2"], 2.)
        for name, count in [("metrics", 9), ("priors", 6)]:
            with (self.out / f"{name}.csv").open(encoding="utf8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), count)
            self.assertEqual(rows[0]["decoder"], M0)
            if name == "metrics":
                self.assertEqual(rows[-1]["pinned_out_rate"], "")
        relu = summary["priors"][4]
        self.assertEqual(relu["prior"], "ppo_clip")
        self.assertEqual(relu["zero_rate"], .75)
        self.assertEqual(relu["delta_zero_rate"], .5)
        self.assertAlmostEqual(relu["angle_tv"], 1-1/36)
        self.assertEqual(summary["priors"][5]["saturated_rate"], .5)
        report = self.report.read_text(encoding="utf8")
        self.assertNotIn(e18.PENDING, report)
        for text in ("M1_relu", "M2_abs", "160000", "NA", "不能断言重训"):
            self.assertIn(text, report)
        with self.assertRaisesRegex(ValueError, "pending"):
            e18.main(self.args)


if __name__ == "__main__":
    unittest.main()
