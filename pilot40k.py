"""Windows PyCharm entry point. No torch/CUDA context in the scheduler."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "pilot40k_66_v1"
ALGS = ("DQN", "DoubleDQN", "DuelingDQN", "PPO")
VALIDATION = tuple(range(3000, 3020))
STEPS, INTERVAL = 40000, 10000
METRICS = ("collection_pct", "success_pct", "two_step_return_pct",
           "stuck_episode_pct", "wall_pct")


def plan(full=False):
    return [(d, r, a, s) for r in ((0, 50, 75, 100) if full else (0,))
            for s in (42, 43, 44) for d in ("M4E", "M3E") for a in ALGS]


def folder(job):
    d, r, a, s = job
    return OUT / f"{d}_R{r}_{a}_{s}"


@contextmanager
def lock(path):
    import msvcrt
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f"已有任务占用 {path}") from exc
        yield  # closing the file releases the lock even on process exit


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, path)


def assess(agent, drone, radius):
    from uav92.maps import make_map
    from uav92.uav_env import UAVEnv
    envs = [UAVEnv(drone, radius) for _ in VALIDATION]
    obs = [e.reset(targets=make_map(seed))[0] for e, seed in zip(envs, VALIDATION)]
    history = [deque([(e.pos, e.mask.tobytes())], maxlen=2) for e in envs]
    rows = [dict(map_seed=s, cycles=0, wall=0, longest_streak=0) for s in VALIDATION]
    streak = [0] * len(envs)
    active = list(range(len(envs)))
    while active:
        actions = agent.act_batch([obs[i] for i in active])
        remaining = []
        for i, action in zip(active, actions):
            e, row = envs[i], rows[i]
            obs[i], _, term, trunc, info = e.step(int(action))
            key = (e.pos, e.mask.tobytes())
            repeat = len(history[i]) == 2 and key == history[i][0]
            history[i].append(key)
            row["cycles"] += int(repeat)
            row["wall"] += int(info["hit_wall"])
            streak[i] = streak[i] + 1 if repeat else 0
            row["longest_streak"] = max(row["longest_streak"], streak[i])
            if term or trunc:
                row.update(steps=e.steps, collected=info["collected_nodes"],
                           success=bool(info["success"]))
            else:
                remaining.append(i)
        active = remaining
    def total(key):
        return sum(row[key] for row in rows)
    n = len(rows)
    return dict(collection_pct=100 * total("collected") / (20*n),
                success_pct=100 * total("success") / n,
                two_step_return_pct=100 * total("cycles") / max(1, total("steps")-n),
                stuck_episode_pct=100 * sum(r["longest_streak"] >= 8 for r in rows) / n,
                wall_pct=100 * total("wall") / total("steps"), maps=rows)


def worker(job):
    from dataclasses import asdict
    import torch
    from uav92.config import environment_config
    from uav92.train_eval import DQN, DoubleDQN, DuelingDQN, PPO, TrainConfig, UAVEnv
    from uav92.train_q import train_q
    from uav92.train_ppo import train_ppo
    from uav92.checkpoint import load, save

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 PyCharm 的 GPU 解释器和显卡驱动")
    d, r, alg, seed = job
    drone = "DJI " + d
    path = folder(job)
    path.mkdir(parents=True, exist_ok=True)
    with lock(path / "worker.lock"):
        if (path / "done.json").exists():
            return
        cfg = TrainConfig(steps=STEPS, eval_every=INTERVAL)
        cfg.validate()
        meta = dict(job=job, config=asdict(cfg), environment=environment_config(),
                    validation=VALIDATION, protocol="pilot40k_66_v1", device="cuda")
        env = UAVEnv(drone, r, seed)
        agent = dict(zip(ALGS, (DQN, DoubleDQN, DuelingDQN, PPO)))[alg](cfg, seed, "cuda")
        checkpoint = path / "latest.pt"
        state = load(checkpoint, env, agent, meta) if checkpoint.exists() else None
        write_json(path / "config.json", meta)
        start = state["step"] if state else 0
        print(f"{path.name} 从 {start} 步开始 | {torch.cuda.get_device_name()}", flush=True)
        clock = time.perf_counter()

        def on_eval(current):
            nonlocal clock
            elapsed = time.perf_counter() - clock
            step = current["step"]
            metrics = assess(agent, drone, r)
            metrics.update(drone=d, radius=r, algorithm=alg, seed=seed, step=step,
                           updates=current["updates"], train_s=round(elapsed, 3),
                           steps_s=round(INTERVAL/elapsed, 2),
                           peak_alloc_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                           reserved_MiB=round(torch.cuda.memory_reserved()/2**20, 1))
            # A checkpoint only commits after its matching report is durable on disk.
            write_json(path / f"eval_{step}.json", metrics)
            save(checkpoint, env, agent, current, meta)
            print(f"{path.name} | Epoch {step//INTERVAL}/4 | {step} 步 | "
                  f"采集 {metrics['collection_pct']:.2f}% | 全采返航 {metrics['success_pct']:.1f}% | "
                  f"两步循环 {metrics['two_step_return_pct']:.2f}% | "
                  f"卡住回合 {metrics['stuck_episode_pct']:.1f}% | {metrics['steps_s']} 步/s | "
                  f"峰值张量 {metrics['peak_alloc_MiB']} MiB | 缓存池 {metrics['reserved_MiB']} MiB",
                  flush=True)
            clock = time.perf_counter()

        train = train_ppo if alg == "PPO" else train_q
        state = train(env, agent, cfg, seed, on_eval, state)
        if state["step"] != STEPS:
            raise RuntimeError("训练步数不完整")
        rows = [json.loads((path / f"eval_{s}.json").read_text(encoding="utf8"))
                for s in range(INTERVAL, STEPS+1, INTERVAL)]
        write_json(path / "session.json", dict(start_step=start))
        write_json(path / "done.json", rows)


def table(name, rows):
    if not rows:
        return
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        os.replace(tmp, path)
    except PermissionError:
        print(f"请关闭 Excel 中的 {name}，可再次运行队列重建汇总", flush=True)


def summarize(jobs):
    rows, groups = [], {}
    for job in jobs:
        done = folder(job) / "done.json"
        if not done.exists():
            continue
        for row in json.loads(done.read_text(encoding="utf8")):
            row.pop("maps")
            rows.append(row)
            if row["step"] == STEPS:
                groups.setdefault(job[:3], []).append(row)
    result = []
    for (d, r, alg), runs in groups.items():
        summary = dict(drone=d, radius=r, algorithm=alg, seeds=len(runs))
        for k in METRICS:
            values = [row[k] for row in runs]
            summary[k] = statistics.mean(values)
            summary[k+"_sd"] = statistics.stdev(values) if len(values)>1 else ""
        result.append(summary)
    table("epochs.csv", rows)
    table("comparison.csv", result)
    return sum(len(v) for v in groups.values())


def monitor(active, started, completed_steps):
    import psutil
    memory = psutil.virtual_memory().available / 2**30
    try:
        result = subprocess.run(["nvidia-smi", "-i", "0",
            "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=4)
        util, used, capacity = result.stdout.strip().split(", ")
    except (OSError, subprocess.SubprocessError, ValueError):
        util = used = capacity = "NA"
    elapsed = time.monotonic()-started
    with (OUT/"hardware.csv").open("a", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["time","active","gpu_pct","used_MiB","total_MiB","available_RAM_GiB",
                             "elapsed_s","completed_job_steps"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), active, util, used, capacity,
                         round(memory, 2), round(elapsed, 2), completed_steps])
    print(f"运行 {active} 组 | GPU {util}% | 显存 {used}/{capacity} MiB | "
          f"可用内存 {memory:.1f} GiB", flush=True)


def schedule(args):
    import psutil
    jobs = plan(args.full)
    OUT.mkdir(parents=True, exist_ok=True)
    with lock(OUT / "queue.lock"):
        pending = deque(j for j in jobs if not (folder(j)/"done.json").exists())
        active, failed = {}, []
        started = time.monotonic()
        last_monitor = started - 30
        completed_steps = 0
        summarize(plan(True))
        print(f"共 {len(jobs)} 组，待运行 {len(pending)} 组，并发上限 {args.workers}，"
              f"每组 4 × 10000 步。输出 {OUT}", flush=True)
        try:
            while pending or active:
                for job, proc in list(active.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    del active[job]
                    if code or not (folder(job)/"done.json").exists():
                        failed.append(job)
                        print(f"失败 {job} 退出码 {code}", flush=True)
                    else:
                        initial = json.loads((folder(job)/"session.json").read_text(encoding="utf8"))["start_step"]
                        completed_steps += STEPS-initial
                        summarize(plan(True))
                        print(f"完成 {job}，本计划已完成 "
                              f"{len(jobs)-len(pending)-len(active)-len(failed)}/{len(jobs)}", flush=True)
                if (OUT/"pause.flag").exists():
                    if not active:
                        print("已暂停。删除 pause.flag 后重新运行。", flush=True)
                        break
                elif pending and len(active) < args.workers and len(failed) < 3:
                    if psutil.virtual_memory().available >= 4*2**30:
                        job = pending.popleft()
                        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                                   "--worker", str(plan(True).index(job))]
                        env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1",
                                   MKL_NUM_THREADS="1", MPLBACKEND="Agg")
                        active[job] = subprocess.Popen(command, cwd=ROOT, env=env)
                    elif not active:
                        raise RuntimeError("可用系统内存不足 4 GiB，暂缓启动。")
                elif not active and failed:
                    break
                if time.monotonic()-last_monitor >= 30:
                    monitor(len(active), started, completed_steps)
                    last_monitor = time.monotonic()
                if active:
                    time.sleep(1)
        finally:
            for proc in active.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in active.values():
                proc.wait()
        elapsed = time.monotonic()-started
        print(f"本次耗时 {elapsed:.1f}s，完成任务折算 {completed_steps/elapsed:.1f} 步/s，"
              f"失败 {failed}，待启动 {len(pending)}。汇总见 {OUT/'comparison.csv'}", flush=True)
        return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=10)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is None:
        sys.exit(schedule(args))
    worker(plan(True)[args.worker])
