"""Cloud CPU checks for E17. No optimizer updates or real training dispatch."""
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from . import e13, e15, e16, e17, monitor, queue, runner
from .batch import FlightBatch
from .config import FogConfig
from .fog_env import FogEnv
from .learners import expected_updates
from .metrics import summarize
from .networks import Actor, weight_hash


class ShortWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_frozen_two_by_two(self):
        spec = e17.frozen_config()
        parent = e17.PLAN / spec["inherit_cfg"]
        self.assertEqual(parent.resolve(), e15.PLAN / "config.yaml")
        self.assertEqual(sha256(parent.read_bytes()).hexdigest(), spec["inherit_sha256"])
        self.assertEqual(spec["dev_sha256"],
                         "910411c0c415e02fb8827a8ca8331a48a9170256c644cd70642c9fcf2585bf6e")
        self.assertFalse(spec["curriculum"])
        self.assertEqual(spec["gates"], e15.GATES)
        self.assertEqual(spec["gates"], e16.GATES)
        world = e15.frozen_config()
        short = e16.frozen_config()
        schedule = world["cfg"]["network"]["schedule"]
        self.assertEqual((schedule["gamma"], schedule["rollout_size"]), (.995, 9600))
        schedule.update(gamma=.99, rollout_size=2000)
        self.assertEqual(spec["cfg"], world["cfg"])
        self.assertEqual(spec["cfg"], short["cfg"])
        self.assertEqual((short["action_space"], short["decoder"]), ("polar_body_frame", "E12"))
        self.assertEqual((spec["action_space"], spec["decoder"]), ("world_frame", "none"))
        # Exclude only run provenance and polar-only decoder parameters.
        metadata = {"experiment", "base", "inherit_cfg", "inherit_sha256"}
        action = {"action_space", "decoder", "initial_heading_rad", "heading_eps_mps",
                  "decoder_sha256"}

        def controls(source, exclude):
            return {k: v for k, v in source.items() if k not in exclude}

        self.assertEqual(controls(spec, metadata), controls(world, metadata))
        self.assertEqual(controls(spec, metadata | action), controls(short, metadata | action))
        self.assertEqual(e15.make_config().network.schedule.rollout_size, 9600)

    def test_identity_and_schedule(self):
        jobs, digest = e17.plan()
        self.assertEqual(list(jobs), ["e17-world-42"])
        job = jobs[e17.KEY]
        self.assertEqual((job.algo, job.seed, job.device, job.lanes, job.budget),
                         ("PPO", 42, "cuda", 16, 160000))
        self.assertEqual(job.validation_steps, (40000, 80000, 160000))
        self.assertTrue(job.save_motion)
        self.assertEqual(json.loads(job.cfg.to_json()), e17.SPEC["cfg"])
        c = job.cfg.network.schedule
        self.assertEqual((c.gamma, c.rollout_size, c.gae_lambda, c.mini_batch_size,
                          c.update_epochs, c.eval_every, c.seeds), (.99, 2000, .95, 100, 5, 40000, (42,)))
        self.assertEqual(divmod(c.rollout_size, job.lanes), (125, 0))
        self.assertEqual(divmod(job.budget, c.rollout_size), (80, 0))
        self.assertEqual(expected_updates(job.budget, "PPO", c), 8000)
        identity = job.identity()
        self.assertEqual(digest, sha256(monitor.encode(identity).encode()).hexdigest())
        self.assertEqual(identity, dict(e16.E16Job().identity(), experiment="V2.2-E17",
                                        base=e17.BASE, freeze_sha256=e17.FREEZE,
                                        action_space="world_frame", decoder="none"))
        self.assertEqual((identity["max_cu"], identity["base"][:7]), (2., "1dfd691"))
        for change in (dict(seed=43), dict(lanes=8), dict(device="cpu"), dict(quick=True),
                       dict(cfg=e15.make_config()), dict(algo="SAC"), dict(smoke=True),
                       dict(diagnostics=True), dict(cfg=FogConfig("bilinear"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                e17.E17Job(**change)

    def test_freeze_tampering(self):
        spec = e17.frozen_config()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("freeze.txt", "plan.md", "config.yaml"):
                (folder / name).write_bytes((e17.PLAN / name).read_bytes())
            self.assertEqual(e17.frozen_config(folder), spec)
            for name in ("freeze.txt", "plan.md", "config.yaml"):
                path = folder / name
                saved = path.read_bytes()
                path.write_bytes(saved + b" ")
                with self.assertRaisesRegex(ValueError, name):
                    e17.frozen_config(folder)
                path.write_bytes(saved)

    def test_stock_world_batch_and_dev_restore(self):
        job = e17.E17Job()
        with patch.object(runner, "PPO") as factory:
            flights, learner = job.components()
            factory.assert_called_once_with(job.cfg, 42, "cuda", 16)
            self.assertIs(learner, factory.return_value)
            restored, _ = job.components()
        self.assertIs(type(flights), FlightBatch)
        for s in e17.DEV:
            flights.registry.load(s, "dev")
        snapshot = flights.snapshot()
        self.assertNotIn("heading", snapshot)
        restored.restore(snapshot)
        e17.verify_dev(restored.registry.manifest[s].combined for s in e17.DEV)
        with self.assertRaises(ValueError):
            e17.verify_dev(["bad"])
        action = torch.zeros(16, 2)
        action[1, 1] = .5
        restored.step(action)
        self.assertEqual(restored.envs[0].pos.tolist(), [0., 0.])
        self.assertEqual(restored.envs[1].pos.tolist(), [0., 6.25])

    def test_two_real_maps_and_early_stop(self):
        actor = Actor(e17.make_config(), "PPO")
        with torch.no_grad():
            for param in actor.parameters():
                param.zero_()
            actor.mean.bias[1] = .16  # +y in world coordinates, reaches the wall late.
        original = FogEnv.step
        logs = {23000: [], 23001: []}

        def record(env, action):
            result = original(env, action)
            logs[env.map_seed].append((action.copy(), result[-1]))
            return result

        with patch.object(FogEnv, "step", record):
            data = e17.validate_world(actor, [23000, 23001], steps=40000)
        self.assertEqual(data["steps"], 40000)
        self.assertEqual(data["actor_sha256"], weight_hash(actor))
        self.assertEqual(data["metrics"], summarize(data["rows"]))
        self.assertEqual(set(data["gates"]), {"cover450", "discovery450", "mean_found450",
                                              "d20_450", "tail_wall_pct", "win", "full", "n"})
        self.assertEqual(data["gates"]["n"], 2)
        for row in data["rows"]:
            log = logs[row["map_seed"]]
            self.assertGreater(len(log), 450)
            self.assertEqual(log[0][0][0], 0.)
            self.assertAlmostEqual(log[0][0][1], actor.mean.bias[1].tanh().item())
            self.assertEqual(row["path_m"][1][0], 0.)
            self.assertGreater(row["path_m"][1][1], 0.)
            self.assertEqual(len(row["path_m"]), row["steps"] + 1)
            self.assertEqual(row["cells450"], log[449][1]["covered_cells"])
            self.assertEqual(row["found450"], log[449][1]["found_nodes"])
            self.assertEqual(row["tail_steps"], 120)
            hits = sum(int(info["hit_wall"]) for _, info in log[-120:])
            self.assertAlmostEqual(row["tail_wall_pct"], 100 * hits / 120)

        def early(env, action):
            if env.map_seed == 23001:
                env.remaining = 1.
            return original(env, action)

        with patch.object(FogEnv, "step", early):
            mixed = e17.validate_world(actor, [23000, 23001])
        normal, short = mixed["rows"]
        self.assertEqual(normal, data["rows"][0])
        self.assertEqual((short["steps"], short["tail_steps"]), (1, 1))
        self.assertEqual(short["cells450"], short["covered_cells"])
        self.assertEqual(short["found450"], short["found_nodes"])
        self.assertAlmostEqual(mixed["gates"]["tail_wall_pct"],
                               (normal["tail_wall_pct"] + short["tail_wall_pct"]) / 2)
        for ids in ([], [23000, 23000], [100000]):
            with self.assertRaises(ValueError):
                e17.validate_world(actor, ids)

    def test_gate_boundaries(self):
        g = dict(n=50, cover450=.8, mean_found450=17., d20_450=.2, tail_wall_pct=4.99)
        for w, band in ((.08, "停止"), (.10, "不扩种子"), (.20, "不扩种子"),
                        (.22, "停止复核"), (.28, "停止复核"), (.30, "复核进步"),
                        (.58, "复核进步"), (.60, "提议跨种子")):
            result = e17.decision(dict(g, win=w))
            self.assertTrue(result["G1"])
            self.assertIn(band, result["G2"])
            self.assertFalse(result["auto_continue"])
        for key, value in (("cover450", .799), ("mean_found450", 16.99),
                           ("d20_450", .18), ("tail_wall_pct", 5.)):
            result = e17.decision(dict(g, win=1., **{key: value}))
            self.assertFalse(result["G1"])
            self.assertIn("停止", result["action"])
            self.assertFalse(result["auto_continue"])
        with self.assertRaises(ValueError):
            e17.decision(dict(g, n=49, win=1.))

    def test_offline_report(self):
        jobs, digest = e17.plan()
        job = jobs[e17.KEY]
        original = FogEnv.step

        def early(env, action):
            env.remaining = 1.  # Synthetic one-step failures on the real dev50 manifest.
            return original(env, action)

        with patch.object(FogEnv, "step", early):
            item = job.evaluate(SimpleNamespace(actor=Actor(job.cfg, "PPO")),
                                SimpleNamespace(registry=e17.MapRegistry()), 40000)
        history = [dict(item, steps=s) for s in job.validation_steps]
        self.assertEqual((item["gates"]["n"], item["gates"]["win"]), (50, 0.))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            entry = dict(queue.record(job), status="finished", steps=job.budget)
            monitor.atomic(root / "logs/status.json", dict(
                experiment=e17.EXPERIMENT, digest=digest, state="finished", jobs={e17.KEY: entry}))
            path = root / "logs" / e17.KEY / "dev.json"
            monitor.atomic(path, history)
            with patch("builtins.print"):
                e17.main(["report", "--quick", "--out", temp])
            summary = monitor.read(root / "summary.json")
            self.assertFalse(summary["decision"]["G1"])
            self.assertEqual(monitor.read(root / "gates.json"), item["gates"])
            bundle, = (root / "reports").glob("*/*.zip")
            with ZipFile(bundle) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("世界系短 GAE", archive.read("report.html").decode())
                self.assertEqual(json.loads(archive.read("summary.json")), summary)
                self.assertEqual(json.loads(archive.read("gates.json")), item["gates"])
                self.assertEqual(json.loads(archive.read("effective.json")), e17.SPEC)
                self.assertEqual(len(archive.read("Y_raw.csv").splitlines()), 151)
                seeds = list(csv.DictReader(archive.read("seed.csv").decode("utf-8-sig").splitlines()))
                self.assertEqual([int(r["steps"]) for r in seeds], list(job.validation_steps))
                self.assertEqual([float(r["mean_episode_steps"]) for r in seeds], [1.] * 3)
                self.assertTrue({"dev.json", "curves.csv", "freeze.txt", "plan.md",
                                 "config.yaml"} <= set(archive.namelist()))
            monitor.atomic(path, history[:-1])
            with self.assertRaises(ValueError):
                e17.evidence(root)
            history[-1]["rows"][0]["tail_hits"] = 2
            monitor.atomic(path, history)
            with self.assertRaises(ValueError):
                e17.evidence(root)

    def test_resume_dispatch_contract(self):
        # Exercise CLI wiring without opening a port, allocating CUDA or running PPO.
        jobs, digest = e17.plan()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = ["train", "--authorized", "--cloud", "--out", temp, "--resume"]
            entry = dict(queue.record(jobs[e17.KEY]), status="paused")
            monitor.atomic(root / "logs/status.json", dict(
                experiment=e17.EXPERIMENT, digest=digest, state="paused", jobs={e17.KEY: entry}))
            web = "http://127.0.0.1:8765/"
            with (patch.object(queue, "require_cloud_linux"),
                  patch.object(queue, "check_cloud_cuda"),
                  patch.object(queue, "exclusive", return_value=nullcontext()),
                  patch.object(e17.replay_checkpoint, "read_file") as read,
                  patch.object(monitor, "tensorboard", return_value=("tb", object())),
                  patch.object(monitor, "live", return_value=nullcontext(web)) as live,
                  patch.object(queue, "dispatch") as dispatch, patch("builtins.print")):
                monitor.atomic(root / "logs/cu.json", {"used_cu": 2.0})
                with self.assertRaisesRegex(RuntimeError, "CU"):
                    e17.main(args)
                read.assert_not_called()
                dispatch.assert_not_called()
                monitor.atomic(root / "logs/cu.json", {"used_cu": 0.1})
                # Mock dispatch leaves status paused. No retry or gate decision.
                with self.assertRaises(SystemExit) as halted:
                    e17.main(args)
                self.assertEqual(halted.exception.code, 3)
                read.assert_called_once_with(root / "checkpoints" / e17.KEY / "resume.pt",
                                             jobs[e17.KEY].identity())
                live.assert_called_once_with(root, 8765)
                dispatch.assert_called_once()
                self.assertEqual(dispatch.call_args.args, (root, jobs, digest))
                kwargs = dispatch.call_args.kwargs
                self.assertEqual(kwargs["experiment"], "V2.2-E17")
                self.assertIs(kwargs["observer_cls"], e13.PolarObserver)
                self.assertTrue(kwargs["resume"])
                self.assertFalse(kwargs["quick"] or kwargs["expand"])
                self.assertIsNone(monitor.read(root / "summary.json")["decision"])

    def test_guards_stop_and_partial_report(self):
        for flag in ("--authorized", "--cloud"):
            with self.assertRaises(PermissionError):
                e17.main(["train", flag])
        with patch.object(queue, "require_cloud_linux"), patch.object(
                torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                e17.main(["train", "--authorized", "--cloud"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            jobs, digest = e17.plan()
            entry = dict(queue.record(jobs[e17.KEY]), status="paused")
            state = dict(experiment=e17.EXPERIMENT, digest=digest, state="paused",
                         jobs={e17.KEY: entry})
            path = root / "logs/status.json"
            monitor.atomic(path, state)
            for used, reached in ((1.99, False), (2., True)):
                monitor.atomic(root / "logs/cu.json", dict(used_cu=used))
                self.assertEqual(e17.budget_reached(root), reached)
            _, bundle = e17.quick_report(root)
            with ZipFile(bundle) as archive:
                self.assertIsNone(json.loads(archive.read("summary.json"))["decision"])
                self.assertIsNone(json.loads(archive.read("gates.json")))
            with patch.object(queue, "request_stop") as stop:
                monitor.atomic(path, dict(state, state="running"))
                e17.main(["stop", "--out", temp])
                stop.assert_called_once_with(root)
                monitor.atomic(path, dict(state, experiment=e13.EXPERIMENT))
                with self.assertRaises(ValueError):
                    e17.main(["stop", "--out", temp])
                stop.assert_called_once_with(root)


if __name__ == "__main__":
    unittest.main()
