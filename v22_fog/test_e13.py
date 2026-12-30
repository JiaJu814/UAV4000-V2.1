"""E13 CPU unit checks, no optimizer step. One real dev trajectory and one early exit."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from . import e13
from .learners import PPO, expected_updates
from .networks import Actor, weight_hash


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_freeze_and_identity(self):
        spec = e13.frozen_config()
        jobs, digest = e13.plan()
        self.assertEqual(list(jobs), ["e13-polar-42"])
        self.assertEqual(len(digest), 64)
        job = jobs[e13.KEY]
        self.assertEqual((job.seed, job.device, job.lanes, job.budget), (42, "cuda", 16, 160000))
        self.assertEqual(job.validation_steps, (40000, 80000, 160000))
        self.assertEqual(json.loads(job.cfg.to_json()), spec["cfg"])
        c = job.cfg.network.schedule
        self.assertEqual((c.gamma, c.gae_lambda, c.rollout_size, c.eval_every,
                          c.mini_batch_size, c.update_epochs), (.995, .95, 9600, 40000, 100, 5))
        self.assertEqual(expected_updates(job.budget, "PPO", c), 7680)
        self.assertEqual(job.budget % c.rollout_size, 6400)
        self.assertEqual(e13.FogConfig("bilinear").network.schedule.rollout_size, 2000)
        identity = job.identity()
        self.assertEqual(identity["experiment"], "V2.2-E13")
        self.assertEqual(identity["action_space"], "polar_body_frame")
        self.assertEqual(identity["decoder"], "E12")
        self.assertEqual(identity["gates"], spec["gates"])
        with self.assertRaises(ValueError):
            e13.E13Job(seed=43)
        with self.assertRaises(ValueError):
            e13.E13Job(device="cpu")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("freeze.txt", "config.yaml", "plan.md"):
                (folder / name).write_bytes((e13.PLAN / name).read_bytes())
            (folder / "config.yaml").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "config.yaml"):
                e13.frozen_config(folder)

    def test_heading_raw_logp_and_restart(self):
        cfg = e13.make_config()
        batch = e13.PolarBatch(cfg, 42, 2)
        # Use the real PPO storage method with controlled draws, no model or update.
        raw = torch.tensor([[1.4, .5], [.25, 0.]])
        logp = torch.tensor([-.9, -.7])
        learner = SimpleNamespace(lanes=2, cfg=cfg.network.schedule, pending=[],
                                  act=lambda frame, steps: (raw.clone(), (logp, torch.zeros(2))))
        learner.observe = PPO.observe.__get__(learner)
        batch.tick(learner, 0)
        np.testing.assert_allclose(batch.heading, [math.pi / 2, 0])
        np.testing.assert_allclose(batch.envs[0].vel, [0., 5.])
        self.assertTrue(torch.equal(learner.pending[0][2], raw))
        self.assertTrue(torch.equal(learner.pending[0][3], logp))
        # Braking to rest preserves the previous nonzero heading.
        raw[0] = torch.tensor([-1., -.5])
        batch.tick(learner, 2)
        np.testing.assert_allclose(batch.envs[0].vel, 0.)
        self.assertAlmostEqual(batch.heading[0], math.pi / 2)
        batch.registry.load(23000, "dev")
        other = e13.PolarBatch(cfg, 42, 2)
        with tempfile.TemporaryDirectory() as temp:
            identity = e13.E13Job().identity()
            path = e13.replay_checkpoint.save(temp, identity, batch.snapshot())
            with self.assertRaises(e13.replay_checkpoint.Incompatible):
                e13.replay_checkpoint.read_file(path, e13.Job(cfg).identity())
            state = e13.replay_checkpoint.read_file(path, identity)
            other.restore(state)
            with self.assertRaises(ValueError):
                other.restore(dict(state, heading=[float("nan"), 0]))
        raw[:] = torch.tensor([[0., 0.], [1., .5]])
        for flights in (batch, other):
            flights.tick(learner, 4)
        np.testing.assert_array_equal(batch.heading, other.heading)
        np.testing.assert_allclose(other.envs[0].vel, [0., 5.])
        for a, b in zip(batch.frame, other.frame):
            self.assertTrue(torch.equal(a, b))
        # Force just lane 0 to its timeout tick. Only that lane should reset.
        batch.envs[0].steps = 599
        _, episodes = batch.tick(learner, 6)
        self.assertEqual([r["lane"] for r in episodes], [0])
        self.assertEqual((batch.envs[0].steps, batch.heading[0]), (0, 0.))
        self.assertGreater(batch.heading[1], 0.)

    def test_real_dev_and_early_terminal(self):
        actor = Actor(e13.make_config(), "PPO")
        with torch.no_grad():
            for p in actor.parameters():
                p.zero_()  # tanh(0,0) means 10 m/s forward.
        observations = {23000: [], 23001: []}
        original = e13.FogEnv.step

        def record(env, action):
            if env.map_seed == 23001:
                env.remaining = 1.  # Synthetic early energy failure, real geometry.
            result = original(env, action)
            observations[env.map_seed].append(result[-1])
            return result

        with patch.object(e13.FogEnv, "step", record):
            data = e13.validate_polar(actor, [23000, 23001], steps=40000)
        self.assertEqual(data["steps"], 40000)
        self.assertEqual(data["actor_sha256"], weight_hash(actor))
        self.assertEqual(data["metrics"], e13.summarize(data["rows"]))
        self.assertEqual(set(data["gates"]), {"cover450", "discovery450", "mean_found450",
                                              "d20_450", "tail_wall_pct", "win", "full", "n"})
        self.assertEqual(data["gates"]["n"], 2)
        normal, early = data["rows"]
        self.assertGreaterEqual(normal["steps"], 450)
        self.assertEqual(early["steps"], 1)
        self.assertEqual(normal["path_m"][1], [6.25, 0.])
        for row in data["rows"]:
            log = observations[row["map_seed"]]
            at = log[min(len(log), 450) - 1]
            self.assertEqual(row["cells450"], at["covered_cells"])
            self.assertEqual(row["found450"], at["found_nodes"])
            self.assertEqual(len(row["path_m"]), row["steps"] + 1)
            self.assertEqual(row["tail_steps"], min(len(log), 120))
            self.assertAlmostEqual(row["tail_wall_pct"],
                                   100 * np.mean([i["hit_wall"] for i in log[-120:]]))
        with self.assertRaises(ValueError):
            e13.validate_polar(actor, [23000, 23000])
        with self.assertRaises(ValueError):
            e13.validate_polar(actor, [100000])

    def test_dev_manifest_and_gates(self):
        registry = e13._Maps(e13.MapRegistry())
        for seed in e13.DEV:
            registry.load(seed, "dev")
        e13.verify_dev(registry.manifest[s].combined for s in e13.DEV)
        with self.assertRaises(ValueError):
            e13.verify_dev(["bad"])
        gates = dict(n=50, cover450=.8, mean_found450=17., d20_450=.2, tail_wall_pct=4.99)
        for w, band in ((.08, "停止"), (.10, "不扩"), (.20, "不扩"), (.22, "未定义"),
                        (.30, "复核进步"), (.60, "提议跨种子")):
            result = e13.decision(dict(gates, win=w))
            self.assertTrue(result["G1"])
            self.assertTrue(result["G2"].startswith(band))
            self.assertFalse(result["auto_continue"])
        for key, value in (("cover450", .799), ("mean_found450", 16.99),
                           ("d20_450", .18), ("tail_wall_pct", 5.)):
            self.assertFalse(e13.decision(dict(gates, win=1., **{key: value}))["G1"])

    def test_job_and_offline_evidence(self):
        # Synthetic one-step failures exercise the real dev50 manifest and report
        # plumbing in a temporary directory, without running a second full rollout.
        jobs, digest = e13.plan()
        job = jobs[e13.KEY]
        learner = SimpleNamespace(actor=Actor(job.cfg, "PPO"))
        flights = SimpleNamespace(registry=e13.MapRegistry())
        original = e13.FogEnv.step

        def early(env, action):
            env.remaining = 1.
            return original(env, action)

        with patch.object(e13.FogEnv, "step", early):
            item = job.evaluate(learner, flights, 40000)
        self.assertEqual(item["gates"]["n"], 50)
        self.assertEqual(item["gates"]["win"], 0.)
        history = [dict(item, steps=s) for s in job.validation_steps]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            entry = dict(e13.queue.record(job), status="finished", steps=job.budget)
            e13.monitor.atomic(root / "logs/status.json", dict(
                experiment=e13.EXPERIMENT, digest=digest, state="finished", jobs={e13.KEY: entry}))
            path = root / "logs" / e13.KEY / "dev.json"
            e13.monitor.atomic(path, history)
            with patch("builtins.print"):
                summary = e13.save_summary(root)
            self.assertFalse(summary["decision"]["G1"])
            self.assertEqual(e13.monitor.read(root / "gates.json"), item["gates"])
            _, bundle = e13.quick_report(root)
            with ZipFile(bundle) as archive:
                self.assertEqual(len(archive.read("Y_raw.csv").splitlines()), 151)
            e13.monitor.atomic(path, history[:-1])
            with self.assertRaises(ValueError):
                e13.evidence(root)

    def test_cli_guards_and_paused_report(self):
        with self.assertRaises(PermissionError):
            e13.main(["train", "--cloud"])
        with patch.object(e13.queue, "require_cloud_linux"), patch.object(
                torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                e13.main(["train", "--authorized", "--cloud"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            jobs, digest = e13.plan()
            entry = e13.queue.record(jobs[e13.KEY])
            entry["status"] = "paused"
            e13.monitor.atomic(root / "logs/status.json", dict(
                experiment=e13.EXPERIMENT, digest=digest, state="paused", jobs={e13.KEY: entry}))
            e13.monitor.atomic(root / "logs/cu.json", {"used_cu": 2.0})
            self.assertTrue(e13.budget_reached(root))
            html, bundle = e13.quick_report(root)
            self.assertIn("机体系极坐标", html.read_text(encoding="utf8"))
            with ZipFile(bundle) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIsNone(json.loads(archive.read("summary.json"))["decision"])


if __name__ == "__main__":
    unittest.main()
