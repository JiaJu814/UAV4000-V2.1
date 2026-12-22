"""Portable, single-job engineering benchmark. No automatic training at import."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

from uav_cont.training_config import ContinuousTrainConfig


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "bench"])
    p.add_argument("--algo", choices=["PPO", "SAC"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--envs", type=int, choices=[1, 8, 16], default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, help="A new, separate directory for this attempt")
    p.add_argument("--from-run", type=Path, help="Read the last snapshot of a stopped attempt")
    args = p.parse_args(argv)
    if args.mode == "bench" and args.out is None:
        p.error("bench requires --out")
    if args.seed < 0:
        p.error("seed must be nonnegative")
    return args


def plan(args):
    cfg = ContinuousTrainConfig(steps=20000, eval_every=10000)
    cfg.validate()
    job = dict(schema=1, task="v21_full_frame_dense", algo=args.algo, device=args.device,
               lanes=args.envs, seed=args.seed, drone="M3E", radius_m=40, config=asdict(cfg))
    # JSON normalization keeps tuple-valued configs comparable across round trips.
    return json.loads(json.dumps(job)), cfg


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


def bench(args, job, cfg):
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
    gpu = args.device == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
    torch.set_num_threads(1)
    # V2.1's network width is a module global; use a fresh process per job.
    init_dim()
    device = torch.device("cuda:0" if gpu else "cpu")
    flights = FlightBatch(job["drone"], job["radius_m"], args.seed, args.envs)
    factory = PPOCollector if args.algo == "PPO" else SACCollector
    learner = factory(cfg, args.seed, device, args.envs)
    steps = 0
    if args.from_run:
        steps = checkpoint.restore(args.from_run, job, flights, learner)
        if not 0 <= steps < cfg.steps or steps % args.envs:
            raise ValueError("Completed or invalid snapshot")
    agent = learner.agent
    if agent.updates != expected_updates(steps, args.algo, cfg):
        raise ValueError("Update count mismatch")
    for key in learner.components:
        obj = getattr(agent, key)
        if isinstance(obj, torch.nn.Module) and any(p.device != device for p in obj.parameters()):
            raise RuntimeError(f"{key} is not on {device}")
    if args.algo == "SAC":
        if learner.replay.data.device != device or agent.log_alpha.device != device:
            raise RuntimeError("SAC storage device mismatch")
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(job=job, git=revision(), python=platform.python_version(), os=platform.system(),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if gpu else None, start_step=steps,
                resume_source=args.from_run.name if args.from_run else None,
                threads=torch.get_num_threads(), pid=os.getpid())
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)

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
            steps += args.envs
            if loss is not None and not math.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {steps}")
            now = time.perf_counter()
            if now - heartbeat >= 5:
                print(f"{args.algo} {device} {steps}/{cfg.steps} updates={agent.updates}", flush=True)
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
            if agent.updates != expected_updates(steps, args.algo, cfg):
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
            if stop or steps % 10000 == 0:
                checkpoint.save(folder, job, steps, flights, learner)
                sync()
                sample["save_s"] = time.perf_counter() - now
            if process is not None:
                mem = process.memory_info()
                ram = max(ram, mem.rss)
                sample["process_peak_working_set_bytes"] = getattr(mem, "peak_wset", None)
            sample["sampled_rss_peak_bytes"] = ram or None
            sample["attempt_wall_s"] = time.perf_counter() - start
            line = json.dumps(sample, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            if stop:
                return
            last, last_cpu, start_steps = time.perf_counter(), time.process_time(), steps


def main():
    args = parse()
    job, cfg = plan(args)
    if args.mode == "plan":
        print(json.dumps(dict(job=job, expected_updates=expected_updates(cfg.steps, args.algo, cfg)),
                         indent=2))
        return
    bench(args, job, cfg)


if __name__ == "__main__":
    main()
