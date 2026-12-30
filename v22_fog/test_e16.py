"""Cloud CPU checks for E16. No optimizer updates or training dispatch."""
import csv
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from . import e13, e16, monitor, queue
from .config import FogConfig
from .learners import expected_updates
from .networks import Actor, weight_hash


class ShortPolarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_freeze_and_single_factor(self):
        spec = e16.frozen_config()
        jobs, digest = e16.plan()
        self.assertEqual(list(jobs), ["e16-polar-42"])
        job = jobs[e16.KEY]
        self.assertEqual((job.algo, job.seed, job.device, job.lanes, job.budget),
                         ("PPO", 42, "cuda", 16, 160000))
        self.assertEqual(job.validation_steps, (40000, 80000, 160000))
        self.assertFalse(spec["curriculum"])
        self.assertTrue(job.save_motion)
        reference = e13.frozen_config()
        parent = (e16.PLAN / spec["inherit_cfg"]).read_bytes()
        self.assertEqual(sha256(parent).hexdigest(), spec["inherit_sha256"])
        self.assertEqual(json.loads(parent), reference)
        # Compare the entire effective tree, including physical and reward defaults.
        schedule = reference["cfg"]["network"]["schedule"]
        self.assertEqual((schedule["gamma"], schedule["rollout_size"]), (.995, 9600))
        schedule.update(gamma=.99, rollout_size=2000)
        self.assertEqual(spec, dict(reference, experiment="V2.2-E16", base="ac40f29",
                                    inherit_cfg="../E13_polar_pilot/config.yaml",
                                    inherit_sha256=spec["inherit_sha256"]))
        self.assertEqual(json.loads(job.cfg.to_json()), reference["cfg"])
        c = job.cfg.network.schedule
        self.assertEqual((c.gamma, c.rollout_size, c.gae_lambda, c.mini_batch_size,
                          c.update_epochs, c.eval_every, c.seeds), (.99, 2000, .95, 100, 5, 40000, (42,)))
        self.assertEqual(divmod(c.rollout_size, job.lanes), (125, 0))
        self.assertEqual(divmod(job.budget, c.rollout_size), (80, 0))
        self.assertEqual(expected_updates(job.budget, "PPO", c), 8000)
        self.assertEqual(FogConfig("bilinear").network.schedule.rollout_size, 2000)
        self.assertEqual(e13.make_config().network.schedule.rollout_size, 9600)

        identity = job.identity()
        self.assertEqual(digest, sha256(monitor.encode(identity).encode()).hexdigest())
        config = job.cfg.to_json()
        self.assertEqual(identity, dict(e13.E13Job().identity(), experiment="V2.2-E16",
                                        base=e16.BASE, freeze_sha256=e16.FREEZE, config=config,
                                        config_sha256=sha256(config.encode()).hexdigest()))
        self.assertEqual((identity["action_space"], identity["decoder"], identity["max_cu"]),
                         ("polar_body_frame", "E12", 2.))
        self.assertEqual(identity["dev_sha256"], spec["dev_sha256"])
        for change in (dict(seed=43), dict(lanes=8), dict(device="cpu"), dict(quick=True),
                       dict(cfg=e13.make_config()), dict(algo="SAC"), dict(smoke=True),
                       dict(diagnostics=True), dict(cfg=FogConfig("bilinear"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                e16.E16Job(**change)

    def test_freeze_tampering(self):
        spec = e16.frozen_config()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("freeze.txt", "plan.md", "config.yaml"):
                (folder / name).write_bytes((e16.PLAN / name).read_bytes())
            self.assertEqual(e16.frozen_config(folder), spec)
            for name in ("freeze.txt", "plan.md", "config.yaml"):
                path = folder / name
                saved = path.read_bytes()
                path.write_bytes(saved + b" ")
                with self.assertRaisesRegex(ValueError, name):
                    e16.frozen_config(folder)
                path.write_bytes(saved)

    def test_polar_components_and_dev_restore(self):
        job = e16.E16Job()
        with patch.object(e16, "PPO") as factory:
            flights, learner = job.components()
            factory.assert_called_once_with(job.cfg, 42, "cuda", 16)
            self.assertIs(learner, factory.return_value)
            restored, _ = job.components()
        self.assertIs(type(flights), e13.PolarBatch)
        for seed in e16.DEV:
            flights.registry.load(seed, "dev")
        action = torch.zeros(16, 2)
        action[1, 1] = .5
        flights.frame = flights.step(action).next_frame
        restored.restore(flights.snapshot())
        e16.verify_dev(restored.registry.manifest[s].combined for s in e16.DEV)
        with self.assertRaises(ValueError):
            e16.verify_dev(["bad"])
        self.assertEqual(restored.heading.tolist(), flights.heading.tolist())
        self.assertEqual(restored.envs[0].pos.tolist(), [6.25, 0.])
        self.assertEqual(restored.envs[1].pos.tolist(), [0., 6.25])

    def test_real_dev_and_early_terminal(self):
        actor = Actor(e16.make_config(), "PPO")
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
            data = e16.validate_polar(actor, [23000, 23001], steps=40000)
        self.assertEqual(data["steps"], 40000)
        self.assertEqual(data["actor_sha256"], weight_hash(actor))
        self.assertEqual(data["metrics"], e16.summarize(data["rows"]))
        self.assertEqual(set(data["gates"]), {"cover450", "discovery450", "mean_found450",
                                              "d20_450", "tail_wall_pct", "win", "full", "n"})
        self.assertEqual(data["gates"]["n"], 2)
        normal, early = data["rows"]
        self.assertGreaterEqual(normal["steps"], 450)
        self.assertEqual(early["steps"], 1)
        self.assertEqual(normal["path_m"][1], [6.25, 0.])
        self.assertAlmostEqual(data["gates"]["tail_wall_pct"],
                               (normal["tail_wall_pct"] + early["tail_wall_pct"]) / 2)
        self.assertEqual(data["gates"]["mean_found450"],
                         (normal["found450"] + early["found450"]) / 2)
        for row in data["rows"]:
            log = observations[row["map_seed"]]
            at = log[min(len(log), 450) - 1]
            self.assertEqual(row["cells450"], at["covered_cells"])
            self.assertEqual(row["found450"], at["found_nodes"])
            self.assertEqual(row["discovery450"], row["found450"] / 20)
            self.assertEqual(row["d20_450"], int(row["found450"] == 20))
            self.assertEqual(len(row["path_m"]), row["steps"] + 1)
            self.assertEqual(row["tail_steps"], min(len(log), 120))
            self.assertAlmostEqual(row["tail_wall_pct"],
                                   100 * sum(i["hit_wall"] for i in log[-120:]) / row["tail_steps"])
        with self.assertRaises(ValueError):
            e16.validate_polar(actor, [23000, 23000])
        with self.assertRaises(ValueError):
            e16.validate_polar(actor, [100000])

    def test_gate_boundaries(self):
        g = dict(n=50, cover450=.8, mean_found450=17., d20_450=.2, tail_wall_pct=4.99)
        for w, band in ((.08, "停止"), (.10, "不扩种子"), (.20, "不扩种子"),
                        (.22, "停止复核"), (.28, "停止复核"), (.30, "复核进步"),
                        (.58, "复核进步"), (.60, "提议跨种子")):
            result = e16.decision(dict(g, win=w))
            self.assertTrue(result["G1"])
            self.assertIn(band, result["G2"])
            self.assertFalse(result["auto_continue"])
        for key, value in (("cover450", .799), ("mean_found450", 16.99),
                           ("d20_450", .18), ("tail_wall_pct", 5.)):
            result = e16.decision(dict(g, win=1., **{key: value}))
            self.assertFalse(result["G1"])
            self.assertIn("停止", result["action"])
            self.assertFalse(result["auto_continue"])
        with self.assertRaises(ValueError):
            e16.decision(dict(g, n=49, win=1.))

    def test_offline_report(self):
        jobs, digest = e16.plan()
        job = jobs[e16.KEY]
        original = e13.FogEnv.step

        def early(env, action):
            env.remaining = 1.  # Synthetic one-step failures on the real dev50 manifest.
            return original(env, action)

        with patch.object(e13.FogEnv, "step", early):
            item = job.evaluate(SimpleNamespace(actor=Actor(job.cfg, "PPO")),
                                SimpleNamespace(registry=e16.MapRegistry()), 40000)
        history = [dict(item, steps=s) for s in job.validation_steps]
        self.assertEqual((item["gates"]["n"], item["gates"]["win"]), (50, 0.))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            entry = dict(queue.record(job), status="finished", steps=job.budget)
            monitor.atomic(root / "logs/status.json", dict(
                experiment=e16.EXPERIMENT, digest=digest, state="finished", jobs={e16.KEY: entry}))
            path = root / "logs" / e16.KEY / "dev.json"
            monitor.atomic(path, history)
            with patch("builtins.print"):
                e16.main(["report", "--quick", "--out", temp])
            summary = monitor.read(root / "summary.json")
            self.assertFalse(summary["decision"]["G1"])
            self.assertEqual(monitor.read(root / "gates.json"), item["gates"])
            bundle, = (root / "reports").glob("*/*.zip")
            with ZipFile(bundle) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("极坐标短 GAE", archive.read("report.html").decode())
                self.assertEqual(json.loads(archive.read("summary.json")), summary)
                self.assertEqual(json.loads(archive.read("gates.json")), item["gates"])
                self.assertEqual(json.loads(archive.read("effective.json")), e16.SPEC)
                self.assertEqual(len(archive.read("Y_raw.csv").splitlines()), 151)
                seeds = list(csv.DictReader(archive.read("seed.csv").decode("utf-8-sig").splitlines()))
                self.assertEqual([int(r["steps"]) for r in seeds], list(job.validation_steps))
                self.assertEqual([float(r["mean_episode_steps"]) for r in seeds], [1.] * 3)
                self.assertTrue({"dev.json", "curves.csv", "freeze.txt", "plan.md",
                                 "config.yaml"} <= set(archive.namelist()))
            monitor.atomic(path, history[:-1])
            with self.assertRaises(ValueError):
                e16.evidence(root)
            history[-1]["rows"][0]["tail_hits"] = 2
            monitor.atomic(path, history)
            with self.assertRaises(ValueError):
                e16.evidence(root)

    def test_resume_dispatch_contract(self):
        # Exercise CLI wiring without opening a port, allocating CUDA or running PPO.
        jobs, digest = e16.plan()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = ["train", "--authorized", "--cloud", "--out", temp, "--resume"]
            entry = dict(queue.record(jobs[e16.KEY]), status="paused")
            monitor.atomic(root / "logs/status.json", dict(
                experiment=e16.EXPERIMENT, digest=digest, state="paused", jobs={e16.KEY: entry}))
            web = "http://127.0.0.1:8765/"
            with (patch.object(queue, "require_cloud_linux"),
                  patch.object(queue, "check_cloud_cuda"),
                  patch.object(queue, "exclusive", return_value=nullcontext()),
                  patch.object(e16.replay_checkpoint, "read_file") as read,
                  patch.object(monitor, "tensorboard", return_value=("tb", object())),
                  patch.object(monitor, "live", return_value=nullcontext(web)) as live,
                  patch.object(queue, "dispatch") as dispatch, patch("builtins.print")):
                monitor.atomic(root / "logs/cu.json", {"used_cu": 2.0})
                with self.assertRaisesRegex(RuntimeError, "CU"):
                    e16.main(args)
                read.assert_not_called()
                dispatch.assert_not_called()
                monitor.atomic(root / "logs/cu.json", {"used_cu": 0.1})
                # Mock dispatch leaves status paused. No retry or gate decision.
                with self.assertRaises(SystemExit) as halted:
                    e16.main(args)
                self.assertEqual(halted.exception.code, 3)
                read.assert_called_once_with(root / "checkpoints" / e16.KEY / "resume.pt",
                                             jobs[e16.KEY].identity())
                live.assert_called_once_with(root, 8765)
                dispatch.assert_called_once()
                self.assertEqual(dispatch.call_args.args, (root, jobs, digest))
                kwargs = dispatch.call_args.kwargs
                self.assertEqual(kwargs["experiment"], "V2.2-E16")
                self.assertIs(kwargs["observer_cls"], e13.PolarObserver)
                self.assertTrue(kwargs["resume"])
                self.assertFalse(kwargs["quick"] or kwargs["expand"])
                self.assertIsNone(monitor.read(root / "summary.json")["decision"])

    def test_guards_stop_and_partial_report(self):
        for flag in ("--authorized", "--cloud"):
            with self.assertRaises(PermissionError):
                e16.main(["train", flag])
        with patch.object(queue, "require_cloud_linux"), patch.object(
                torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                e16.main(["train", "--authorized", "--cloud"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            jobs, digest = e16.plan()
            entry = dict(queue.record(jobs[e16.KEY]), status="paused")
            state = dict(experiment=e16.EXPERIMENT, digest=digest, state="paused",
                         jobs={e16.KEY: entry})
            path = root / "logs/status.json"
            monitor.atomic(path, state)
            for used, reached in ((1.99, False), (2., True)):
                monitor.atomic(root / "logs/cu.json", dict(used_cu=used))
                self.assertEqual(e16.budget_reached(root), reached)
            _, bundle = e16.quick_report(root)
            with ZipFile(bundle) as archive:
                self.assertIsNone(json.loads(archive.read("summary.json"))["decision"])
                self.assertIsNone(json.loads(archive.read("gates.json")))
            with patch.object(queue, "request_stop") as stop:
                monitor.atomic(path, dict(state, state="running"))
                e16.main(["stop", "--out", temp])
                stop.assert_called_once_with(root)
                monitor.atomic(path, dict(state, experiment=e13.EXPERIMENT))
                with self.assertRaises(ValueError):
                    e16.main(["stop", "--out", temp])
                stop.assert_called_once_with(root)


if __name__ == "__main__":
    unittest.main()
