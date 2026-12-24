"""Temporary, synthetic fixtures. No real devices, learner, remote network or browser."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from v22_fog import __main__ as cli
from v22_fog import alerts, monitor, queue, report, runner
from v22_fog.metrics import summarize


class LocalFiles(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class SchedulerTests(LocalFiles):
    def test_cloud_cli_is_opt_in(self):
        with patch.object(cli, "check_environment") as check, patch.object(cli, "launch") as launch:
            cli.main(["check"])
            cli.main(["check", "--cloud"])
            self.assertEqual(check.call_args_list, [call(cloud=False), call(cloud=True)])
            for command in ("train", "resume", "quick"):
                extra = ["--pilot-passed"] if command == "resume" else []
                cli.main([command, "--cloud", "--authorized", *extra])
                launch.assert_called_once_with(resume=command == "resume", quick=command == "quick",
                                               authorized=True, expand=command == "resume",
                                               port=8765, cloud=True)
                launch.reset_mock()

    def test_cloud_authorization_and_platform_gates(self):
        with patch.object(queue, "exclusive", side_effect=AssertionError("unexpected launch")) as lock:
            with patch.object(queue.sys, "platform", "linux"):
                for command in ("train", "resume", "quick"):
                    with self.assertRaises(PermissionError):
                        cli.main([command, "--cloud"])
                with self.assertRaisesRegex(RuntimeError, "Windows"):
                    queue.launch(authorized=True)
            with patch.object(queue.sys, "platform", "win32"):
                with self.assertRaisesRegex(RuntimeError, "Linux"):
                    cli.main(["check", "--cloud"])
                with self.assertRaisesRegex(RuntimeError, "Linux"):
                    queue.launch(authorized=True, cloud=True)
            lock.assert_not_called()
        with patch.object(queue.sys, "platform", "linux"), patch.object(queue, "exclusive"), \
                patch("torch.cuda.is_available", return_value=False), \
                patch.object(monitor, "tensorboard") as board:
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                queue.launch(authorized=True, cloud=True)
            board.assert_not_called()

    def test_quick_dev_cli_targets_best_with_authorization(self):
        folder = "outputs/V22/quick/checkpoints/quick-42"
        args = ["quick", "--stage", "dev", "--folder", folder]
        with patch.object(cli, "development", return_value={}) as dev:
            with self.assertRaises(SystemExit):
                cli.main(args)
            dev.assert_not_called()
            cli.main([*args, "--authorized"])
            dev.assert_called_once_with(Path(folder), "best.pt")
            dev.reset_mock()
            cli.main([*args, "--authorized", "--cloud"])
            dev.assert_called_once_with(Path(folder), "best.pt")

    def test_quick_last_tick_commits_one_traced_validation(self):
        jobs, _ = queue.quick_plan()
        job = replace(jobs["quick-42"], device="cpu")
        state = dict(experiment="V22-quick", current="quick-42",
                     jobs={"quick-42": queue.record(job)})
        observer = queue.Observer(self.root, state, MagicMock())
        folder = self.root / "checkpoints/quick-42"
        folder.mkdir(parents=True)
        checkpoint = dict(steps=11984, log="old", validation=[], episodes=[],
                          learner={}, flights={}, rng=runner.checkpoint.rng_state())
        row = dict(map_seed=23000, reason="timeout", path_m=[[0., 0.]],
                   radius_m=600., horizon=600)
        result = dict(rows=[row], metrics=dict(full=0., win=0., n=1), actor_sha256="hash")
        with patch.object(runner, "FlightBatch") as batch, patch.object(runner, "PPO") as ppo, \
                patch.object(runner.checkpoint, "restore", return_value=(checkpoint, "resume.pt")), \
                patch.object(runner, "weight_hash", return_value="hash"), \
                patch.object(runner, "validate", return_value=result) as validate:
            flights, learner = batch.return_value, ppo.return_value
            flights.tick.return_value = (None, [])
            flights.envs, flights.registry.manifest, flights.pool.exposure = [], {}, {}
            learner.cfg, learner.parts, learner.updates = job.cfg.network.schedule, (), 600
            learner.actor.state_dict.return_value = {}
            learner.snapshot.return_value = flights.snapshot.return_value = {}
            runner.run_job(job, folder, resume=True, observer=observer)
        validate.assert_called_once()
        self.assertTrue(validate.call_args.kwargs["trace"])
        self.assertEqual(list(validate.call_args.args[1]), list(range(23000, 23050)))
        for name in ("12000.pt", "best.pt", "final.pt"):
            packet = runner.checkpoint.read_file(folder / name, job.identity(), "actor")
            self.assertEqual(packet["steps"], 12000)
        self.assertEqual(monitor.read(observer.logs / "dev.json"), [result])
        latest = monitor.read(observer.logs / "latest.json")
        self.assertEqual(latest["steps"], 12000)
        self.assertEqual(latest["paths"], [row])

    def test_lock_rejects_overlap_and_releases_on_error(self):
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with queue.exclusive(self.root):
                self.assertIn("pid", monitor.read(self.root / "owner.json"))
                with self.assertRaises(RuntimeError):
                    with queue.exclusive(self.root):
                        self.fail("second lock acquired")
                raise ValueError("interrupted")
        with queue.exclusive(self.root):
            self.assertTrue((self.root / "training.lock").is_file())
        self.assertFalse((self.root / "owner.json").exists())

    def test_manifest_and_drift(self):
        jobs, digest = queue.e01()
        self.assertEqual(len(digest), 64)
        self.assertEqual(next(iter(jobs)), "bilinear-42")
        self.assertEqual(sum(j.budget for j in jobs.values()), 1440000)
        self.assertTrue(all(j.diagnostics for j in jobs.values()))
        data = monitor.read(queue.PLAN / "config.yaml")
        data["cfg"]["rx_w"] = 1.
        path = self.root / "config.yaml"
        monitor.atomic(path, data)
        with self.assertRaises(ValueError):
            queue.e01(path)

    def test_nine_pycharm_modules(self):
        files = sorted((queue.PROJECT / ".run").glob("V22 *.run.xml"))
        self.assertEqual(len(files), 9)
        for file, cmd in zip(files, "check tests quick train resume independent-test report monitor stop".split()):
            cfg = ElementTree.parse(file).find("configuration")
            self.assertIsNone(cfg.find("module"))
            opts = {o.get("name"): o.get("value") for o in cfg.findall("option")}
            self.assertEqual(opts["SCRIPT_NAME"], "v22_fog")
            self.assertEqual(opts["MODULE_MODE"], "true")
            self.assertEqual(opts["PARAMETERS"], cmd if cmd in ("check", "tests")
                             else cmd + " $Prompt$")
            self.assertNotIn("--authorized", opts["PARAMETERS"])
            self.assertNotIn("--pilot-passed", opts["PARAMETERS"])

    def test_pilot_barrier_reentry_and_skip(self):
        jobs, digest = queue.e01()
        def dispatch(resume=False, expand=False):
            queue.dispatch(self.root, jobs, digest, resume=resume, expand=expand,
                           quick=False, writer_cls=MagicMock(), urls={})

        ran = []
        def finish(observer, job, folder, resume):
            ran.append(observer.key)
            folder.mkdir(parents=True)
            observer.job["steps"] = job.budget
            return "finished"

        with patch.object(queue.Observer, "run", finish), patch.object(
                queue.replay_checkpoint, "read_file", return_value={"steps": 160000}):
            dispatch()
            self.assertEqual(ran, ["bilinear-42"])
            self.assertEqual(monitor.snapshot(self.root)["state"], "pilot_review")
            with self.assertRaises(FileExistsError):
                dispatch()
            with self.assertRaises(PermissionError):
                dispatch(True)
            dispatch(True, True)
            self.assertEqual(ran, list(jobs))
            status = monitor.snapshot(self.root)
            self.assertEqual(status["counts"]["finished"], 9)
            self.assertEqual(sum(status["counts"].values()), 9)
            with self.assertRaises(ValueError):
                dispatch(True, True)

    def test_stop_is_bound_to_session(self):
        state = dict(current="A", session="new", experiment="quick",
                     jobs={"A": dict(steps=80, attempt=1)})
        observer = queue.Observer(self.root, state, MagicMock())
        monitor.atomic(self.root / "stop.json", "old")
        self.assertFalse(observer.stopping())
        monitor.atomic(self.root / "stop.json", "new")
        self.assertTrue(observer.stopping())

    def test_stop_waits_through_validation_and_retains_request_on_timeout(self):
        status = dict(session="one", state="running", pid=123, jobs={})
        monitor.atomic(self.root / "logs/status.json", status)
        with patch.object(queue.time, "monotonic", side_effect=[0, 100, 179, 180]), \
                patch.object(queue.time, "sleep") as sleep:
            with self.assertRaises(TimeoutError):
                queue.request_stop(self.root)
        self.assertEqual(sleep.call_args_list, [call(.5), call(.5)])
        self.assertEqual(monitor.read(self.root / "stop.json"), "one")

    def test_resume_checks_terminal_snapshot_before_new_attempt(self):
        jobs, digest = queue.quick_plan()
        name = "quick-42"
        entry = dict(queue.record(jobs[name]), status="running", steps=11984, attempt=3)
        status = dict(experiment="V22-quick", current=name, digest=digest,
                      state="running", pid=123, jobs={name: entry})
        monitor.atomic(self.root / "logs/status.json", status)
        (self.root / "checkpoints" / name).mkdir(parents=True)
        row = dict(attempt=3, steps=12000, win=.5)
        monitor.append(self.root / "logs" / name / "metrics.jsonl", row)
        history = [dict(steps=12000, rows=[], metrics=dict(win=.5, full=.6, n=50))]
        saved = dict(steps=12000, status="finished", validation=history)
        writer = MagicMock()
        with patch.object(queue.replay_checkpoint, "restore", return_value=(saved, "resume.pt")), \
                patch.object(queue.replay_checkpoint, "read_file", return_value={"steps": 12000}), \
                patch.object(queue.Observer, "run") as run:
            queue.dispatch(self.root, jobs, digest, resume=True, expand=False, quick=True,
                           writer_cls=writer, urls={})
        run.assert_not_called()
        writer.assert_not_called()
        view = monitor.snapshot(self.root)
        self.assertEqual(view["state"], "finished")
        self.assertEqual(view["jobs"][name]["attempt"], 3)
        self.assertEqual(view["jobs"][name]["best_step"], 12000)
        self.assertEqual(view["history"], [row])
        self.assertEqual(monitor.read(self.root / "logs" / name / "dev.json"), history)

    def test_resume_increments_attempt_only_for_unfinished_job(self):
        jobs, digest = queue.quick_plan()
        name = "quick-42"
        entry = dict(queue.record(jobs[name]), status="paused", steps=10000, attempt=1)
        monitor.atomic(self.root / "logs/status.json", dict(experiment="V22-quick",
                       digest=digest, state="paused", jobs={name: entry}))
        (self.root / "checkpoints" / name).mkdir(parents=True)
        saved = dict(steps=10000, status="paused", validation=[])
        with patch.object(queue.replay_checkpoint, "restore", return_value=(saved, "resume.pt")), \
                patch.object(queue.Observer, "run", return_value="paused") as run:
            queue.dispatch(self.root, jobs, digest, resume=True, expand=False, quick=True,
                           writer_cls=MagicMock(), urls={})
        run.assert_called_once_with(jobs[name], self.root / "checkpoints" / name, True)
        self.assertEqual(monitor.snapshot(self.root)["jobs"][name]["attempt"], 2)

    def test_failed_job_persists_alert_no_retry(self):
        jobs, digest = queue.e01()
        with patch.object(queue.Observer, "run", side_effect=FloatingPointError("NaN")) as run:
            with self.assertRaises(FloatingPointError):
                queue.dispatch(self.root, jobs, digest, resume=False, expand=False,
                               quick=False, writer_cls=MagicMock(), urls={})
        run.assert_called_once()
        result = monitor.snapshot(self.root)
        self.assertEqual(result["counts"]["failed"], 1)
        self.assertEqual(result["alerts"][0]["kind"], "nonfinite_loss")

    def test_authorization_and_missing_resume(self):
        with self.assertRaises(PermissionError):
            queue.launch()
        jobs, digest = queue.e01()
        with self.assertRaises(ValueError):
            queue.dispatch(self.root, jobs, digest, resume=True, expand=False,
                           quick=False, writer_cls=MagicMock(), urls={})


class AlertTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.a = alerts.Alerts(self.events.append)

    def test_nonfinite_loss_and_regression(self):
        for _ in range(20):
            self.a.loss(1.)
        self.a.loss(11.)
        self.a.validation(.7)
        self.a.validation(.5)
        self.assertFalse(self.a.pause)
        for bad in (float("inf"), float("nan")):
            self.a.loss(bad)
        self.assertTrue(self.a.pause)
        self.assertEqual([x["kind"] for x in self.events],
                         ["loss_spike","dev_drop_pp","nonfinite_loss","nonfinite_loss"])
        json.dumps(self.events, allow_nan=False)

    def test_memory_window_disk_stall_and_heartbeat(self):
        ok = dict(ram_pct=96, disk_gib=50)
        for _ in range(2):
            self.a.resources(ok, 1, 5)
        self.assertFalse(self.events)
        self.a.resources(dict(ok, disk_gib=4), 300, 11)
        self.assertEqual({x["kind"] for x in self.events},
                         {"memory_high","disk_low","no_progress","heartbeat_gap"})
        self.assertTrue(self.a.pause)

    def test_return_excluded_wall_and_loop(self):
        env = SimpleNamespace(discovered=np.ones(20, bool), left_s=np.zeros(20),
                              steps=1, rx_s=0., pos=(0, 0), map_seed=100000)
        for _ in range(121):
            self.a.motion(0, env, 50000)
        self.assertFalse(self.events)
        env.discovered[:] = False
        for i in range(121):
            env.pos = (2 + i % 3, 100)
            self.a.motion(0, env, 39999)
            angle = i * np.pi / 8  # 7.5 turns, opposite endpoints
            env.pos = (1000 + 80*np.cos(angle), 1000 + 80*np.sin(angle))
            self.a.motion(1, env, 39999)
            env.pos = (500 + 10*i, 500)
            self.a.motion(2, env, 39999)
            env.pos = (500 + 4*abs(i-60), 500)  # arc 480 < 3*240
            self.a.motion(3, env, 39999)
        self.assertEqual([x["kind"] for x in self.events],
                         ["boundary_stall", "circling", "no_rx", "no_rx"])
        self.assertFalse(any(e["pause"] for e in self.events))

    def wall(self, lanes, ticks, start=40000, warmup=0):
        env = SimpleNamespace(discovered=np.zeros(20, bool), steps=1, rx_s=0.,
                              pos=(3995, 30), map_seed=100000)
        for t in range(ticks):
            for lane in lanes:
                self.a.motion(lane, env, start + t*16, warmup)
        return env

    def test_motion_requires_two_persistent_lanes_after_warmup(self):
        self.wall([0, 1], 241, start=30000)
        self.wall([0, 1], 240, warmup=50000)
        self.wall([0, 1], 120, start=50000)
        self.wall([0], 120, start=52000)
        self.assertFalse(self.a.pause)
        self.wall([1], 120, start=52000)
        self.assertTrue(self.a.pause)
        self.assertEqual(self.events[-1]["persistent_lanes"], [0, 1])

    def test_cross_episode_streak_and_reception_reset(self):
        env = self.wall([0, 1, 2], 121)
        env.steps = 0
        for lane in range(3):
            self.a.motion(lane, env, 42000)
        env.steps, env.rx_s = 1, .5
        for t in range(121):
            self.a.motion(2, env, 42016 + t*16)
        self.wall([0], 120, start=42016)
        self.assertFalse(self.a.pause)
        self.wall([1], 120, start=42016)
        self.assertEqual(self.events[-1]["persistent_lanes"], [0, 1])
        self.assertTrue(self.a.pause)


class MonitorTests(LocalFiles):
    def test_last_5000_metrics_even_above_old_byte_limit(self):
        logs = self.root / "logs"
        monitor.atomic(logs / "status.json", dict(state="paused", current="A",
                       jobs={"A": dict(attempt=1)}))
        (logs / "A").mkdir()
        with (logs / "A/metrics.jsonl").open("w", encoding="utf8") as stream:
            for i in range(5001):
                stream.write(json.dumps(dict(attempt=1, steps=39999+i,
                                             win=.5 if i == 1 else None, pad="x"*60)) + "\n")
        history = monitor.snapshot(self.root)["history"]
        self.assertEqual(len(history), 5000)
        self.assertEqual((history[0]["steps"], history[0]["win"]), (40000, .5))
        self.assertEqual(history[-1]["steps"], 44999)

    def test_no_rx_limits_console_only(self):
        state = dict(experiment="quick", current="A", jobs={"A": dict(attempt=1, steps=128)})
        observer = queue.Observer(self.root, state, MagicMock())
        with patch("builtins.print") as output, \
                patch.object(queue.time, "monotonic", side_effect=[10, 11, 40]):
            for _ in range(3):
                observer.alert(dict(kind="no_rx"))
            observer.alert(dict(kind="boundary_stall"))
        self.assertEqual(output.call_count, 3)
        self.assertEqual(len(monitor.tail(observer.logs / "alerts.jsonl")), 4)

    def test_retry_stop_read_and_preserve_missing_default(self):
        state = dict(current="A", session="new", jobs={"A": dict(steps=0)})
        observer = queue.Observer(self.root, state, MagicMock())
        with patch.object(Path, "read_bytes", side_effect=[PermissionError] * 4 + [b'"new"']), \
                patch.object(monitor.time, "sleep") as sleep:
            self.assertTrue(observer.stopping())
            self.assertEqual(sleep.call_args_list, [call(.025)] * 4)
        self.assertFalse(observer.stopping())

    def test_status_permission_failure_is_not_missing(self):
        with patch.object(Path, "read_bytes", side_effect=PermissionError) as read, \
                patch.object(monitor.time, "sleep") as sleep:
            with self.assertRaises(PermissionError):
                queue.request_stop(self.root)
            self.assertEqual(read.call_count, 5)
            self.assertEqual(sleep.call_args_list, [call(.025)] * 4)

    def test_same_step_merge_does_not_reuse_previous_attempt(self):
        path = self.root / "logs"
        monitor.atomic(path / "status.json", dict(state="paused", current="A",
                       jobs={"A": dict(attempt=2, validation_step=None)}))
        for item in (dict(attempt=1, steps=128, win=.7),
                     dict(attempt=2, steps=64, loss=1.),
                     dict(attempt=2, steps=64, reward=3.)):
            monitor.append(path / "A/metrics.jsonl", item)
        monitor.atomic(path / "A/latest.json", dict(steps=128, paths=[{}]))
        view = monitor.snapshot(self.root)
        self.assertEqual(view["history"], [dict(attempt=2, steps=64, loss=1., reward=3.)])
        self.assertFalse(view.get("paths"))

    def test_stale_readonly_and_terminal(self):
        path = self.root / "logs/status.json"
        self.assertEqual(monitor.snapshot(self.root)["jobs"], {})
        self.assertFalse(path.exists())
        state = dict(heartbeat=100, state="running", jobs={"A": {}}, current="A")
        monitor.atomic(path, state)
        self.assertFalse(monitor.snapshot(self.root, now=110)["stale"])
        self.assertTrue(monitor.snapshot(self.root, "../../private", 111)["stale"])
        self.assertEqual(monitor.read(path), state)
        monitor.atomic(path, dict(state, state="finished"))
        self.assertFalse(monitor.snapshot(self.root, now=200)["stale"])

    def test_writer_uses_same_values_and_steps(self):
        writer = MagicMock()
        state = dict(experiment="quick", current="A", jobs={"A": dict(attempt=1, steps=128)})
        observer = queue.Observer(self.root, state, writer)
        observer.event(dict(event="update", steps=128, loss=.125))
        row = monitor.tail(observer.logs / "metrics.jsonl")[0]
        writer.add_scalar.assert_any_call("loss", row["loss"], row["steps"],
                                          walltime=row["heartbeat"])
        self.assertEqual(state["jobs"]["A"]["loss"], row["loss"])

    def test_loopback_has_no_write_route(self):
        with patch.object(monitor, "ThreadingHTTPServer") as server:
            monitor.server(self.root, 0)
            address, handler = server.call_args.args
            self.assertEqual(address, ("127.0.0.1", 0))
            self.assertFalse(hasattr(handler, "do_POST"))
            fake = MagicMock(path="/train")
            handler.do_GET(fake)
            fake.send_error.assert_called_once_with(404)
            self.assertFalse(list(self.root.iterdir()))


class ReportTests(LocalFiles):
    @staticmethod
    def dev_rows():
        return [dict(success=False, full=False, failure="not_found_all", reason="timeout",
                     steps=600, approach_s=0., approach_m=0., total_energy_j=10.,
                     collected_nodes=0, service_fraction=0., map_seed=m,
                     map_hashes=dict(combined=str(m)), path_m=[[0., 0.]])
                for m in range(23000, 23050)]

    def test_quick_report_uses_committed_steps_and_track_geometry(self):
        jobs, digest = queue.quick_plan()
        name = "quick-42"
        entry = dict(queue.record(jobs[name]), status="finished", steps=12000, best_step=12000)
        monitor.atomic(self.root / "logs/status.json", dict(experiment="V22-quick",
                       digest=digest, state="finished", jobs={name: entry}))
        rows = self.dev_rows()
        rows[0].update(radius_m=800., horizon=800)
        monitor.atomic(self.root / "logs" / name / "dev.json",
                       [dict(steps=12000, rows=rows, metrics=summarize(rows))])
        data = report.evidence(self.root)
        self.assertEqual((data["meta"]["actual"], data["meta"]["expected"]), (50, 50))
        self.assertEqual(data["meta"]["jobs"][name]["validation_steps"], [12000])
        self.assertEqual((data["raw"][0]["radius_m"], data["raw"][0]["horizon"]), (800., 800))
        self.assertTrue(data["seeds"][0]["best"])
        self.assertIn("r.radius_m/10", monitor.PLAYER_JS)
        self.assertIn("r.horizon-t", monitor.PLAYER_JS)
        self.assertNotIn("600-t", monitor.PLAYER_JS)

    def test_empty_archive_is_explicit_and_excludes_private_files(self):
        (self.root / "secret.pt").write_bytes(b"secret")
        page, bundle = report.generate(self.root)
        text = page.read_text(encoding="utf8")
        self.assertIn("未执行", text)
        self.assertNotIn("https://", text)
        self.assertNotIn(str(self.root), text)
        with ZipFile(bundle) as z:
            self.assertIsNone(z.testzip())
            self.assertNotIn("secret.pt", z.namelist())
            self.assertEqual(z.read("report.html"), page.read_bytes())
            self.assertTrue(z.read("Y_raw.csv").startswith(b"\xef\xbb\xbf"))
            self.assertEqual(json.loads(z.read("status.json"))["actual"], 0)

    def test_development_aggregation_and_duplicate_rejection(self):
        jobs, digest = queue.e01()
        status = dict(digest=digest, state="paused", jobs={k: queue.record(j) for k,j in jobs.items()})
        monitor.atomic(self.root / "logs/status.json", status)
        rows = self.dev_rows()
        item = dict(steps=40000, rows=rows, metrics=summarize(rows))
        path = self.root / "logs/bilinear-42/dev.json"
        monitor.atomic(path, [item])
        result = report.evidence(self.root)
        self.assertEqual(result["meta"]["actual"], 50)
        self.assertEqual(result["seeds"][0]["win"], 0)
        self.assertIsNone(result["summary"][0]["sd_win"])
        self.assertIsNone(result["summary"][0]["worst_seed"])
        self.assertEqual(result["meta"]["jobs"]["bilinear-42"]["validation_steps"], [40000])
        self.assertEqual(result["meta"]["jobs"]["bilinear-43"]["validation_steps"], [])
        monitor.atomic(path, [item, dict(item, steps=80000)])
        data = report.evidence(self.root)
        self.assertEqual(data["meta"]["jobs"]["bilinear-42"]["validation_steps"], [40000, 80000])
        self.assertIn("steps.slice().reverse()", report.page(data))
        self.assertNotIn("[160000,80000,40000]", report.page(data))
        monitor.atomic(path, [item, item])
        with self.assertRaises(ValueError):
            report.evidence(self.root)
