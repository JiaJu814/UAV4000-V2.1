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
OUT = ROOT / "outputs" / "pilot40k_all_b1024_gpu_v4"
ALGS = ("DQN", "DoubleDQN", "DuelingDQN", "PPO")
VALIDATION = tuple(range(3000, 3020))
STEPS, INTERVAL = 40000, 10000
from uav92.pilot_metrics import METRICS, TrainingCounts, assess


def plan():
    return [(d, r, a, s) for r in (0, 50, 75, 100)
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


def worker(job, keep_resume):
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
        cfg = TrainConfig(steps=STEPS, eval_every=INTERVAL, batch_size=1024)
        cfg.validate()
        meta = dict(job=job, config=asdict(cfg), environment=environment_config(),
                    validation=VALIDATION, protocol="pilot40k_all_b1024_gpu_v4", device="cuda")
        env = UAVEnv(drone, r, seed)
        agent = dict(zip(ALGS, (DQN, DoubleDQN, DuelingDQN, PPO)))[alg](cfg, seed, "cuda")
        checkpoint = path / "latest.pt"
        state = load(checkpoint, env, agent, meta) if checkpoint.exists() else None
        if alg != "PPO" and state is None:
            from uav92.agents.replay import GPUReplay
            agent.reset_exploration()
            state = dict(obs=env.reset()[0], step=0, updates=0,
                         replay=GPUReplay(cfg.buffer_size, seed, agent.device))
        write_json(path / "config.json", meta)
        start = state["step"] if state else 0
        previous = (json.loads((path / f"eval_{start}.json").read_text(encoding="utf8"))
                    if start else {})
        counts = TrainingCounts(previous.get("train_episodes", 0))
        print(f"{path.name} 从 {start} 步开始", flush=True)
        clock = time.perf_counter()

        def on_eval(current):
            nonlocal clock
            elapsed = time.perf_counter() - clock
            step = current["step"]
            metrics = assess(agent, drone, r, VALIDATION,
                             export=(path, job) if step == STEPS else None)
            metrics.update(train_episodes=counts.completed, epoch_episodes=counts.epoch_count,
                           partial_episode_steps=env.steps, validation_episodes=len(VALIDATION),
                           last_loss=counts.loss)
            counts.epoch_count = 0
            metrics.update(drone=d, radius=r, algorithm=alg, seed=seed, step=step, epoch=step//INTERVAL, epoch_steps=INTERVAL,
                           updates=current["updates"], train_s=round(elapsed, 3),
                           steps_s=round(INTERVAL/elapsed, 2))
            # A checkpoint only commits after its matching report is durable on disk.
            write_json(path / f"eval_{step}.json", metrics)
            save(checkpoint, env, agent, current, meta)
            print(f"{path.name} | Epoch {step//INTERVAL}/{STEPS//INTERVAL} | 本轮 {INTERVAL} 步 | 累计 {step}/{STEPS} 步 | "
                  f"本轮完成 {metrics['epoch_episodes']} 回合，累计 {counts.completed} | "
                  f"采集 {metrics['collection_pct']:.2f}% | 全采返航 {metrics['success_pct']:.1f}% | "
                  f"两步循环 {metrics['two_step_return_pct']:.2f}% | "
                  f"卡住回合 {metrics['stuck_episode_pct']:.1f}% | {metrics['steps_s']} 步/s",
                  flush=True)
            clock = time.perf_counter()

        train = train_ppo if alg == "PPO" else train_q
        state = train(env, agent, cfg, seed, on_eval, state, progress=counts)
        if state["step"] != STEPS:
            raise RuntimeError("训练步数不完整")
        rows = [json.loads((path / f"eval_{s}.json").read_text(encoding="utf8"))
                for s in range(INTERVAL, STEPS+1, INTERVAL)]
        # Publish the inference weights before marking completion. An interrupted
        # export can be retried from the intact final checkpoint.
        weights = (dict(actor=agent.actor.state_dict(), critic=agent.critic.state_dict())
                   if alg == "PPO" else dict(online=agent.online.state_dict()))
        tmp = path / "final.pt.tmp"
        torch.save(dict(meta=meta, step=STEPS, **weights), tmp)
        os.replace(tmp, path / "final.pt")
        write_json(path / "session.json", dict(start_step=start, keep_resume=keep_resume))
        write_json(path / "done.json", [{k: v for k, v in row.items() if k != "maps"}
                                        for row in rows])
        if not keep_resume:
            try:
                checkpoint.unlink()
            except OSError as exc:
                print(f"已完成，保留未能清理的断点 {checkpoint}: {exc}", flush=True)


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
            row.pop("maps", None)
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
    final = [r for r in rows if r["step"] == STEPS]
    for summary in result:
        d, r = summary["drone"], summary["radius"]
        base = json.loads((OUT / f"greedy_{d}_{r}.json").read_text(encoding="utf8"))
        for k in METRICS:
            summary[k+"_vs_greedy"] = summary[k] - base[k]
    table("final_by_seed.csv", final)
    table("epochs.csv", rows)
    table("comparison.csv", result)
    keys = ("collection_pct", "success_pct", "two_step_return_pct")
    compact = []
    for row in result:
        item = dict(机型=row["drone"], 半径米=row["radius"], 算法=row["algorithm"],
                    已完成种子数=row["seeds"])
        for key, label in zip(keys, ("采集率", "全采返航率", "两步循环率")):
            item[label+"(%)"] = round(row[key], 3)
            item[label+"相对Greedy差值(百分点)"] = round(row[key+"_vs_greedy"], 3)
        item["平均能耗(J)"] = round(row["total_energy_J"], 2)
        item["平均奖励"] = round(row["mean_reward"], 3)
        compact.append(item)
    table("核心指标对照.csv", compact)
    return sum(len(v) for v in groups.values())


def schedule(args):
    import psutil
    jobs = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    with lock(OUT / "queue.lock"):
        from uav92.baselines import Greedy
        baselines = []
        for d, radius in sorted({job[:2] for job in jobs}):
            ref = OUT / f"greedy_{d}_{radius}.json"
            if not ref.exists():
                print(f"计算同图基线 {d} R={radius}", flush=True)
                write_json(ref, assess(Greedy(), "DJI " + d, radius, VALIDATION))
            base = json.loads(ref.read_text(encoding="utf8"))
            base.pop("maps")
            baselines.append(dict(drone=d, radius=radius, algorithm="Greedy", **base))
        table("greedy.csv", baselines)
        pending = deque(j for j in jobs if not (folder(j)/"done.json").exists())
        active, failed = {}, []
        started = time.monotonic()
        completed_steps = 0
        summarize(plan())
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
                        summarize(plan())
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
                                   "--worker", str(plan().index(job))]
                        if args.keep_resume:
                            command.append("--keep-resume")
                        env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1",
                                   MKL_NUM_THREADS="1", MPLBACKEND="Agg")
                        active[job] = subprocess.Popen(command, cwd=ROOT, env=env)
                    elif not active:
                        raise RuntimeError("可用系统内存不足 4 GiB，暂缓启动。")
                elif not active and failed:
                    break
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
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--keep-resume", action="store_true", help="完成后保留完整续训断点")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is None:
        sys.exit(schedule(args))
    worker(plan()[args.worker], args.keep_resume)
