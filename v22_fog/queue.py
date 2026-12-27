"""Serial V22 scheduler. Only explicit CLI calls acquire the machine-local lock."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from . import alerts, monitor, replay_checkpoint
from .config import FogConfig, FIRST_ARMS
from .runner import Job, run_job, selection_key, tier1_jobs

PROJECT = Path(__file__).resolve().parents[1]
HOME = PROJECT / "outputs/V22"
ROOT = HOME / "E01"
PLAN = PROJECT / "experiments/V2.2/E01_position_channel"
STATES = ("waiting", "running", "paused", "finished", "failed", "cancelled")


@contextmanager
def exclusive(directory=HOME):
    """Keep a stable inode. The kernel releases the lock even after a crash."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "training.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("V22 训练锁不可用，禁止重复启动") from exc
        owner = directory / "owner.json"
        monitor.atomic(owner, dict(pid=os.getpid(), started=time.time()))
        try:
            yield
        finally:
            owner.unlink(missing_ok=True)


def e01(path=PLAN / "config.yaml"):
    raw = path.read_bytes()
    data = json.loads(raw)
    jobs = [replace(job, diagnostics=True) for job in tier1_jobs()]
    expected = dict(experiment="V2.2-E01", algorithm="PPO", device="cuda", lanes=16,
                    diagnostics=True, seeds=[42, 43, 44], modes=list(FIRST_ARMS),
                    pilot="bilinear-42", parallel=1, save_every=10000,
                    cfg=json.loads(jobs[0].cfg.to_json()),
                    monitor=dict(period_s=alerts.PERIOD, stall_s=alerts.STALL,
                                 disk_gib=alerts.MIN_DISK_GIB, ram_pct=alerts.MAX_RAM_PERCENT,
                                 no_rx_steps=alerts.WINDOW),
                    decision=dict(margin_pp=6, shuffle_pp=2, additional_jobs=0))
    if data != expected:
        raise ValueError("E01 配置与预登记代码不一致")
    return {f"{j.cfg.mode}-{j.seed}": j for j in jobs}, sha256(raw).hexdigest()


def quick_plan():
    job = Job(FogConfig("bilinear"), quick=True)
    digest = sha256(monitor.encode(job.identity()).encode()).hexdigest()
    return {"quick-42": job}, digest


def record(job):
    return dict(status="waiting", steps=0, budget=job.budget, attempt=0, algo=job.algo,
                mode=job.cfg.mode, drone=job.cfg.drone, radius_m=job.cfg.radius_m,
                horizon=job.cfg.horizon,
                seed=job.seed, device=job.device, lanes=job.lanes, assistance=job.cfg.world.assistance,
                replay="cpu" if job.algo == "SAC" else "NA · PPO", loss=None, reward=None,
                win=None, full=None, validation_step=None, checkpoint=None)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def publish(root, state):
    counts = Counter(j["status"] for j in state["jobs"].values())
    if set(counts).difference(STATES):
        raise ValueError("非法队列状态")
    run_s = time.time() - state.get("started", time.time())
    jobs = state["jobs"].values()
    steps = sum(j["steps"] for j in jobs)
    budget = sum(j["budget"] for j in jobs)
    delta = steps - state.get("initial_steps", 0)
    state.update(heartbeat=time.time(), time=timestamp(), total=len(state["jobs"]),
                 steps=steps, budget=budget, session_s=round(max(0, run_s), 1),
                 eta_s=round(run_s*(budget-steps)/delta) if delta > 0 else None,
                 counts={k: counts[k] for k in STATES},
                 next_job=next((k for k, j in state["jobs"].items()
                                if j["status"] == "waiting"), None))
    monitor.atomic(root / "logs/status.json", state)


def request_stop(root, timeout=180):
    path = root / "logs/status.json"
    status = monitor.read(path, {})
    if status.get("state") != "running":
        raise RuntimeError("没有运行中的队列")
    token = status["session"]
    monitor.atomic(root / "stop.json", token)
    print(f"已请求安全停止 · PID {status['pid']}，等待断点与退出确认", flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = monitor.read(path)
        if current["session"] != token:
            raise RuntimeError("队列已切换，需核对旧会话")
        if current["state"] != "running" and monitor.read(HOME / "owner.json") is None:
            print(current["state"], current["jobs"], flush=True)
            if current["state"] == "failed":
                raise RuntimeError("异常退出，检查最后有效断点")
            return
        time.sleep(.5)
    raise TimeoutError("请求已保留，尚未确认退出，请查看 08 和 PID，勿重复启动")


class Observer:
    """Capture scalar events at their real steps, with a separate wall-clock pulse."""
    def __init__(self, root, state, writer):
        self.root, self.state, self.writer = root, state, writer
        self.key = state["current"]
        self.job = state["jobs"][self.key]
        self.logs = root / "logs" / self.key
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.rules = alerts.Alerts(self.alert)
        self.warmup = 0
        self.next_no_rx_print = 0.
        self.started = self.progress = self.last = time.monotonic()
        self.initial = self.job["steps"]
        self.error = None
        self.validation = None

    def base(self):
        return dict(experiment=self.state["experiment"], job=self.key,
                    attempt=self.job["attempt"], steps=self.job["steps"], time=timestamp())

    def alert(self, event):
        data = dict(self.base(), **event)
        self.job["alert"] = event["kind"]
        monitor.append(self.logs / "alerts.jsonl", data)
        if event["kind"] == "no_rx":
            now = time.monotonic()
            if now < self.next_no_rx_print:
                return
            self.next_no_rx_print = now + alerts.NO_RX_PRINT_S
        print("告警", monitor.encode(data), flush=True)

    def phase(self, name):
        with self.lock:
            self.job["phase"] = name
            self.progress = time.monotonic()
            if name == "validation":
                self.job["phase_started"] = timestamp()

    def tick(self, steps, envs):
        with self.lock:
            self.progress = time.monotonic()
            self.job["steps"] = steps
            for i, env in enumerate(envs):
                self.rules.motion(i, env, steps, self.warmup)

    def recovered(self, history):
        self.committed(history)
        with self.lock:
            if history:
                self.rules.best = max(h["metrics"]["win"] for h in history)

    def committed(self, history):
        # Only checkpoint-backed evaluations are reportable. On fallback this
        # also removes provisional results beyond the recovered step.
        if len(history) != self.validation:
            monitor.atomic(self.logs / "dev.json", history)
            self.validation = len(history)
            self.display(history)
        with self.lock:
            self.job["checkpoint"] = self.job["steps"] or None
            if history:
                self.job["best_step"] = max(history, key=selection_key)["steps"]

    def display(self, history):
        latest = history[-1] if history else None
        tracks = [] if not latest else [
            dict(map_seed=row["map_seed"], reason=row["reason"], path_m=row["path_m"],
                 radius_m=row.get("radius_m", self.job.get("radius_m")),
                 horizon=row.get("horizon", self.job.get("horizon")))
            for row in latest["rows"] if "path_m" in row]
        monitor.atomic(self.logs / "latest.json",
                       dict(steps=latest["steps"] if latest else None, paths=tracks))
        with self.lock:
            m = latest["metrics"] if latest else {}
            self.job.update(validation_step=latest["steps"] if latest else None,
                            full=m.get("full"), win=m.get("win"), n=m.get("n"))

    def event(self, row):
        key = row["event"]
        with self.lock:
            j = self.job
            if key == "start":
                self.initial = j["steps"] = row["steps"]
                j.update(phase="training", source=row["source"])
            elif key == "update":
                self.rules.loss(row["loss"])
                j.update(loss=row["loss"], loss_step=row["steps"])
            elif key == "episodes":
                j.update(reward=float(sum(r["r_train"] for r in row["rows"]) / len(row["rows"])),
                         reward_step=row["steps"])
            elif key == "validation":
                self.display([row["record"]])
                if self.state.get("experiment","").startswith("V2.2-E06-"):
                    if self.rules.best is not None and self.rules.best-j["win"] >= .16-1e-12:
                        self.rules.warn("e06_regression",j["win"],True)
                    if j["full"]>=.5 and j["full"]-j["win"]>=.30-1e-12:
                        self.rules.warn("e06_return_gap",j["full"]-j["win"],True)
                self.rules.validation(j["win"])
                j["validation_time"] = timestamp()
            elif key == "checkpoint":
                j.update(checkpoint=row["steps"], saved=timestamp())
            if key in ("start", "checkpoint", "validation"):
                monitor.append(self.logs / "events.jsonl", dict(self.base(), event=key,
                               source=row.get("source"), status=row.get("status")))
            if key in ("update", "episodes", "validation"):
                keys = {"update": ("loss",), "episodes": ("reward",),
                        "validation": ("full", "win", "n")}[key]
                self.metrics({k: j[k] for k in keys})

    def metrics(self, data):
        row = dict(self.base(), heartbeat=time.time(), **data)
        monitor.append(self.logs / "metrics.jsonl", row)
        monitor.scalars(self.writer, row)

    def pulse(self):
        resource = monitor.resources(self.root)
        with self.lock:
            j, now = self.job, time.monotonic()
            elapsed = now - self.started
            rate = (j["steps"] - self.initial) / max(elapsed, .001)
            idle = now - self.progress
            self.rules.resources(resource, idle, now - self.last)
            self.last = now
            j.update(elapsed_s=round(elapsed, 1), steps_s=round(rate, 2),
                     percent=round(100*j["steps"]/j["budget"], 2),
                     eta_s=round((j["budget"]-j["steps"])/rate) if rate > 0 else None,
                     idle_s=round(idle, 1), **resource)
            self.metrics(dict(resource, steps_s=j["steps_s"], elapsed_s=j["elapsed_s"],
                              percent=j["percent"], idle_s=j["idle_s"]))
            publish(self.root, self.state)
            line = dict(self.base(), counts=self.state["counts"], **j)
            print(monitor.encode(line), flush=True)
            monitor.append(self.logs / "console.jsonl", line)

    def stopping(self):
        if (self.state.get("experiment") in ("V2.2.1-E04","V2.2.1-E04b")
                and self.job["attempt"]==1 and self.job["steps"]>=8000):
            return True
        if (self.state.get("experiment","").startswith("V2.2-E06-")
                and self.state["experiment"].endswith("_split")
                and self.job["attempt"] == 1 and self.job["steps"] >= 8000):
            return True
        return (self.rules.pause or self.error is not None
                or monitor.read(self.root / "stop.json") == self.state["session"])

    def watch(self):
        try:
            while not self.done.wait(alerts.PERIOD):
                self.pulse()
        except Exception as exc:
            self.error = exc
            print("监控故障，申请安全暂停", repr(exc), flush=True)

    def run(self, job, folder, resume):
        self.warmup = job.cfg.network.schedule.warmup if job.algo == "SAC" else 0
        self.initial = self.job["steps"]
        self.pulse()
        if self.stopping():
            return "paused"
        thread = threading.Thread(target=self.watch, daemon=True)
        thread.start()
        try:
            result = run_job(job, folder, resume=resume, stop_requested=self.stopping,
                             observer=self)
        finally:
            self.done.set()
            thread.join()
        if self.error:
            raise RuntimeError("监控故障") from self.error
        self.pulse()
        return result["status"]


def restore_job(folder, job, entry):
    """Return committed history for a finished job, None when work remains."""
    if not folder.exists():
        if entry["steps"] or entry["checkpoint"]:
            raise FileNotFoundError("已有进度但作业目录缺失")
        return None
    state, source = replay_checkpoint.restore(folder, job.identity())
    if state["status"] == "finished":
        if state["steps"] != job.budget:
            raise ValueError("完成断点与预算不一致")
        packet = replay_checkpoint.read_file(folder / "final.pt", job.identity(), "actor")
        if packet["steps"] != job.budget:
            raise ValueError("final 步数错误")
        entry.update(steps=job.budget, status="finished", phase="finished", source=source)
        return state["validation"]
    if state["steps"] >= job.budget:
        raise ValueError("断点未标记完成但已达预算，禁止自动重跑")
    entry.update(steps=state["steps"], source=source)
    return None


def dispatch(root, jobs, digest, *, resume, expand, quick, writer_cls, urls, experiment="V2.2-E01", observer_cls=Observer):
    path = root / "logs/status.json"
    state = monitor.read(path)
    if resume:
        if not state or state["digest"] != digest or list(state["jobs"]) != list(jobs):
            raise ValueError("无匹配的队列清单")
        if state["state"] == "finished":
            raise ValueError("队列已完成")
        if state["state"] == "pilot_review" and state["jobs"][next(iter(jobs))]["status"] != "finished":
            raise ValueError("先导未完成，拒绝扩批")
        if expand and not state.get("pilot_passed") and state["state"] != "pilot_review":
            raise ValueError("先导尚未完成")
        if state["state"] == "pilot_review" and not expand:
            raise PermissionError("需先审核先导结果再授权扩批")
        if state["state"] == "running":
            name = state["current"]
            if name:
                monitor.append(root / "logs" / name / "alerts.jsonl",
                               dict(time=timestamp(), job=name, kind="unclean_exit",
                                    value=state["pid"], pause=True))
        for entry in state["jobs"].values():
            if entry["status"] == "running":
                entry["status"] = "paused"
    else:
        if state is not None or (root / "checkpoints").exists() or expand:
            raise FileExistsError("禁止覆盖或跳过先导，请检查队列")
        state = dict(experiment="V22-quick" if quick else experiment, digest=digest,
                     jobs={key: record(job) for key, job in jobs.items()})
    state.update(state="running", session=uuid.uuid4().hex, pid=os.getpid(),
                 started=time.time(), initial_steps=sum(j["steps"] for j in state["jobs"].values()),
                 current=None, pilot_passed=bool(expand or state.get("pilot_passed")), **urls)
    print(state["experiment"], root, os.getpid(), sys.executable, urls,
          len(jobs), list(jobs), "cuda", flush=True)
    monitor.append(root / "logs/queue.jsonl", dict(time=timestamp(), pid=os.getpid(),
                   jobs=list(jobs), resume=resume, expand=expand, session=state["session"], **urls))
    publish(root, state)
    for index, (key, job) in enumerate(jobs.items()):
        if index and not quick and not state["pilot_passed"]:
            state["state"] = "pilot_review"
            break
        entry = state["jobs"][key]
        if monitor.read(root / "stop.json") == state["session"]:
            state["state"] = "paused"
            break
        state["current"] = key
        logs = root / "logs" / key
        folder = root / "checkpoints" / key
        try:
            if entry["status"] == "finished":
                if not folder.exists():
                    raise FileNotFoundError("完成作业目录缺失")
                # Never dispatch an already completed job.
                final = replay_checkpoint.read_file(folder / "final.pt", job.identity(), "actor")
                if final["steps"] != job.budget:
                    raise ValueError("完成作业权重不匹配")
                continue
            # A crash may leave both terminal packets ahead of status.json.
            # Repair the projection in the original attempt without opening a writer.
            history = restore_job(folder, job, entry)
            if history is not None:
                Observer(root, state, None).recovered(history)
                publish(root, state)
                continue
            if monitor.read(root / "stop.json") == state["session"]:
                state["state"] = "paused"
                break
            entry.update(attempt=entry["attempt"]+1, phase="init", status="running",
                         alert=None, loss=None, reward=None, error=None, loss_step=None,
                         reward_step=None, validation_time=None, best_step=None, saved=None,
                         validation_step=None, win=None, full=None, n=None)
            publish(root, state)
            tb = root / "tensorboard" / key / str(entry["attempt"])
            with writer_cls(log_dir=str(tb)) as writer:
                observer = observer_cls(root, state, writer)
                entry["status"] = observer.run(job, folder, folder.exists())
                if entry["status"] != "finished" or observer.stopping():
                    state["state"] = "paused"
                    break
            publish(root, state)
        except BaseException as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:500])
            print("异常终止", key, entry["error"], flush=True)
            state["state"] = "failed"
            publish(root, state)
            monitor.append(logs / "alerts.jsonl", dict(job=key, time=timestamp(),
                           attempt=entry["attempt"], steps=entry["steps"], pause=True,
                           kind="nonfinite_loss" if isinstance(exc, FloatingPointError)
                           else "abnormal_exit", value=entry["error"]))
            raise
    else:
        state["state"] = "finished"
    publish(root, state)
    print(state["state"], state["counts"], flush=True)


def require_cloud_linux():
    if sys.platform != "linux":
        raise RuntimeError(f"--cloud 仅支持 Linux，当前平台 {sys.platform}")


def check_cloud_cuda(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("--cloud 需要可用的 CUDA，禁止 CPU 降级")
    print("profile=cloud", "torch", torch.__version__, "CUDA", torch.version.cuda,
          "GPU", torch.cuda.get_device_name(0), flush=True)


def launch(*, resume=False, expand=False, quick=False, authorized=False, port=8765,
           cloud=False):
    if not authorized:
        if cloud:
            raise PermissionError("--cloud 仍需本轮执行授权和 --authorized")
        raise PermissionError("未确认本轮执行授权。正式队列还须通过 Windows 前置验收")
    if cloud:
        require_cloud_linux()
    elif sys.platform != "win32":
        raise RuntimeError("仅 Windows 执行端可派发")
    if quick and expand:
        raise ValueError("快速验证无扩批")
    if quick:
        root = HOME / "quick"
        jobs, digest = quick_plan()
    else:
        root = ROOT
        jobs, digest = e01()
    with exclusive():
        import torch
        if cloud:
            check_cloud_cuda(torch)
        elif not torch.cuda.is_available() or torch.version.cuda != "12.8":
            raise RuntimeError("需要可用的 CUDA 12.8，禁止 CPU 降级")
        url, writer = monitor.tensorboard(root)
        with monitor.live(root, port) as web:
            dispatch(root, jobs, digest, resume=resume, expand=expand, quick=quick,
                     writer_cls=writer, urls=dict(web=web, tensorboard=url))
