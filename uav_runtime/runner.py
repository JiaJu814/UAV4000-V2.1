"""Shared V2.1 PPO/SAC training loop. Counts transitions across all lanes."""
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=Path(__file__).resolve().parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def expected_updates(steps, algo, cfg):
    if algo == "PPO":
        return (steps // cfg.rollout_size) * (cfg.rollout_size // cfg.mini_batch_size) * cfg.update_epochs
    return max(0, steps // cfg.train_freq - cfg.warmup // cfg.train_freq)


def run_job(job, cfg, folder, from_run=None, *, output=None):
    """The optional V2.1 output handler records losses and runs frozen validation."""
    import numpy as np
    import torch
    from v21_final.training import init_dim
    from .batch import FlightBatch
    from .learners import PPOCollector, SACCollector
    from . import checkpoint

    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    algo, lanes = job["algo"], job["lanes"]
    if algo not in ("PPO", "SAC") or job["device"] not in ("cpu", "cuda"):
        raise ValueError("Invalid algorithm or device")
    checks = job.get("checks", [])
    if folder.exists():
        raise FileExistsError(f"Use a new output directory: {folder}")
    if from_run is not None and not (from_run / "resume.pt").is_file() and not (from_run / "previous.pt").is_file():
        raise FileNotFoundError("No training snapshot in --from-run")
    if lanes not in (1, 8, 16) or cfg.steps % 2000 or any(k % 2000 for k in checks):
        raise ValueError("Budgets and checks must align with 2000-step windows")
    if bool(checks) != (output is not None):
        raise ValueError("Validation checks require the training output handler")
    gpu = job["device"] == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
    torch.set_num_threads(1)
    # V2.1's network width is a module global; use a fresh process per job.
    init_dim()
    device = torch.device("cuda:0" if gpu else "cpu")
    flights = FlightBatch(job["drone"], job["radius_m"], job["seed"], lanes)
    factory = PPOCollector if algo == "PPO" else SACCollector
    learner = factory(cfg, job["seed"], device, lanes)
    steps = 0
    if from_run:
        steps = checkpoint.restore(from_run, job, flights, learner)
        if not 0 <= steps < cfg.steps or steps % lanes:
            raise ValueError("Completed or invalid snapshot")
    agent = learner.agent
    if agent.updates != expected_updates(steps, algo, cfg):
        raise ValueError("Update count mismatch")
    for key in learner.components:
        obj = getattr(agent, key)
        if isinstance(obj, torch.nn.Module) and any(p.device != device for p in obj.parameters()):
            raise RuntimeError(f"{key} is not on {device}")
    if algo == "SAC":
        if learner.replay.data.device != device or agent.log_alpha.device != device:
            raise RuntimeError("SAC storage device mismatch")
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(job=job, git=revision(), python=platform.python_version(), os=platform.system(),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if gpu else None, start_step=steps,
                resume_source=from_run.name if from_run else None,
                threads=torch.get_num_threads(), pid=os.getpid())
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)

    if output is not None:
        output.start(meta, from_run)

    def sync():
        if gpu:
            torch.cuda.synchronize()

    if gpu:
        torch.cuda.reset_peak_memory_stats()
    sync()
    start = last = heartbeat = time.perf_counter()
    start_steps = steps
    ram = 0
    last_cpu = time.process_time()
    pause = folder / "pause.flag"
    with (folder / "metrics.jsonl").open("x", encoding="utf-8") as log:
        while steps < cfg.steps:
            loss = learner.tick(flights, steps)
            steps += lanes
            if loss is not None and not math.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {steps}")
            if output is not None and loss is not None and steps // 1000 != (steps - lanes) // 1000:
                output.record_loss(steps, loss, learner)
            now = time.perf_counter()
            if now - heartbeat >= 5:
                print(f"{algo} {device} {steps}/{cfg.steps} updates={agent.updates}", flush=True)
                if output is not None:
                    output.progress(steps, "训练")
                heartbeat = now
            # Avoid a remote filesystem lookup at every environment step.
            if steps % 400:
                continue
            if process is not None:
                ram = max(ram, process.memory_info().rss)
            stop = steps < cfg.steps and pause.exists()
            if not stop and steps % 2000:
                continue
            sync()
            now, cpu = time.perf_counter(), time.process_time()
            if agent.updates != expected_updates(steps, algo, cfg):
                raise RuntimeError("Update budget violated")
            flights.audit()
            delta = now - last
            sample = dict(step=steps, updates=agent.updates, window=steps - start_steps,
                          train_s=delta, steps_s=(steps - start_steps) / delta,
                          cpu_s=cpu - last_cpu, train_episodes=flights.episodes,
                          train_full=flights.full, train_success=flights.success,
                          timed=steps > 12000 and steps - start_steps == 2000 and steps % 2000 == 0,
                          allocated_peak=torch.cuda.max_memory_allocated() if gpu else None,
                          reserved_peak=torch.cuda.max_memory_reserved() if gpu else None,
                          state="paused" if stop else "finished" if steps == cfg.steps else "running")
            if steps in checks:
                # CPU policy loading reseeds torch. Keep training RNGs untouched.
                with torch.random.fork_rng(devices=[0] if gpu else []):
                    sample["validation"] = output.validate(steps, agent)
                sync()
                sample["validation_s"] = time.perf_counter() - now
                stop = steps < cfg.steps and pause.exists()
                if stop:
                    sample["state"] = "paused"
            if stop or steps % 10000 == 0 or steps in checks:
                save_start = time.perf_counter()
                checkpoint.save(folder, job, steps, flights, learner)
                sync()
                sample["save_s"] = time.perf_counter() - save_start
            if process is not None:
                mem = process.memory_info()
                ram = max(ram, mem.rss)
                sample["process_peak_working_set_bytes"] = getattr(mem, "peak_wset", None)
            sample["sampled_rss_peak_bytes"] = ram or None
            sample["attempt_wall_s"] = time.perf_counter() - start
            line = json.dumps(sample, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            if output is not None:
                phase = "暂停" if stop else "完成" if steps == cfg.steps else "训练"
                output.progress(steps, phase)
            if stop:
                return
            last, last_cpu, start_steps = time.perf_counter(), time.process_time(), steps
