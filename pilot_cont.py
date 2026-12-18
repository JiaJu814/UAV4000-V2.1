"""Step 1 continuous 2D pilot runner (mirrors pilot40k.py multi-process scheduler)."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "pilot_cont_v21"
ALGS = ("PPO", "SAC", "TD3", "DDPG", "A2C", "DiscreteDoubleDQN")
VALIDATION = tuple(range(3000, 3020))


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, path)


def run_single_job(drone_short: str, radius: float, alg: str, seed: int, steps: int,
                   eval_every: int, map_mode: str, device: str):
    import torch
    from uav_cont.config import environment_config
    from uav_cont.training_config import ContinuousTrainConfig
    from uav_cont.uav_env import UAVContEnv
    from uav_cont.evaluate import evaluate_policy
    from uav_cont.agents import SAC, TD3, DDPG, ContinuousPPO, ContinuousA2C, DiscreteDoubleDQN
    from uav_cont.agents.replay_cont import ContinuousReplay
    from uav_cont.agents.discrete_dqn import DiscreteReplay

    torch.set_num_threads(1)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --device cpu for CPU smoke test")

    drone = f"DJI {drone_short}"
    out_dir = OUT / f"{drone_short}_R{int(radius)}_{alg}_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "done.json").exists():
        return

    cfg = ContinuousTrainConfig(steps=steps, eval_every=eval_every)
    cfg.validate()
    write_json(out_dir / "config.json", {
        "job": [drone_short, radius, alg, seed],
        "config": asdict(cfg),
        "environment": environment_config(map_mode=map_mode),
        "validation": list(VALIDATION),
        "device": device,
    })

    env = UAVContEnv(drone=drone, radius=radius, seed=seed, map_mode=map_mode)
    obs, _ = env.reset()
    rng = np.random.default_rng(seed)

    if alg in ("SAC", "TD3", "DDPG"):
        agent = {"SAC": SAC, "TD3": TD3, "DDPG": DDPG}[alg](cfg, seed, device)
        replay = ContinuousReplay(cfg.buffer_size, seed, device)
        for step in range(1, cfg.steps + 1):
            if step <= cfg.warmup:
                action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                action = agent.act(obs, explore=True)
            next_obs, r, term, trunc, _ = env.step(action)
            replay.add(obs, action, r, next_obs, term, trunc)
            obs = env.reset()[0] if (term or trunc) else next_obs
            if step > cfg.warmup and step % cfg.train_freq == 0 and len(replay) >= cfg.batch_size:
                agent.update(replay.sample(cfg.batch_size))
            if step % cfg.eval_every == 0:
                res = evaluate_policy(drone, radius, lambda _e, o: agent.act(o, explore=False), VALIDATION, map_mode)
                write_json(out_dir / f"eval_{step}.json", res)

    elif alg in ("PPO", "A2C"):
        agent = (ContinuousPPO if alg == "PPO" else ContinuousA2C)(cfg, seed, device)
        rollout_len = cfg.rollout_size if alg == "PPO" else cfg.a2c_rollout_size
        buf_s, buf_a, buf_lp, buf_r, buf_v, buf_d = [], [], [], [], [], []
        for step in range(1, cfg.steps + 1):
            action, logp, val = agent.act(obs, explore=True)
            next_obs, r, term, trunc, _ = env.step(action)
            done = term or trunc
            buf_s.append(obs); buf_a.append(action); buf_lp.append(logp)
            buf_r.append(r); buf_v.append(val); buf_d.append(done)
            obs = env.reset()[0] if done else next_obs
            if len(buf_s) == rollout_len:
                last_v = 0.0 if done else agent.value(obs)
                agent.update((
                    np.asarray(buf_s, dtype=np.float32),
                    np.asarray(buf_a, dtype=np.float32),
                    np.asarray(buf_lp, dtype=np.float32),
                    np.asarray(buf_r, dtype=np.float32),
                    np.asarray(buf_v, dtype=np.float32),
                    np.asarray(buf_d, dtype=np.float32),
                ), last_v)
                buf_s.clear(); buf_a.clear(); buf_lp.clear()
                buf_r.clear(); buf_v.clear(); buf_d.clear()
            if step % cfg.eval_every == 0:
                res = evaluate_policy(drone, radius, lambda _e, o: agent.act(o, explore=False), VALIDATION, map_mode)
                write_json(out_dir / f"eval_{step}.json", res)

    elif alg == "DiscreteDoubleDQN":
        agent = DiscreteDoubleDQN(cfg, seed, device)
        replay = DiscreteReplay(cfg.buffer_size, seed, device)
        for step in range(1, cfg.steps + 1):
            action_xy, a_idx = agent.act(obs, step=step, explore=True)
            next_obs, r, term, trunc, _ = env.step(action_xy)
            replay.add(obs, a_idx, r, next_obs, term, trunc)
            if term or trunc:
                obs, _ = env.reset()
                agent.reset_exploration()
            else:
                obs = next_obs
            if step > cfg.warmup and step % cfg.q_train_freq == 0 and len(replay) >= cfg.q_batch_size:
                agent.update(replay.sample(cfg.q_batch_size))
            if step % cfg.target_every == 0:
                agent.sync()
            if step % cfg.eval_every == 0:
                res = evaluate_policy(drone, radius, lambda _e, o: agent.act(o, explore=False), VALIDATION, map_mode)
                write_json(out_dir / f"eval_{step}.json", res)
    else:
        raise ValueError(f"Unknown algorithm: {alg}")

    torch.save(agent.state_dict(), out_dir / "final.pt")
    write_json(out_dir / "done.json", {"step": cfg.steps, "updates": agent.updates})


def run_greedy(map_mode: str):
    from uav_cont.baselines import greedy_action
    from uav_cont.config import RADII
    from uav_cont.evaluate import evaluate_policy

    rows = []
    for d in ("M4E", "M3E"):
        for r in RADII:
            res = evaluate_policy(f"DJI {d}", r, lambda e, _o: greedy_action(e), VALIDATION, map_mode)
            write_json(OUT / f"greedy_{d}_R{int(r)}.json", res)
            rows.append({
                "drone": d, "radius": int(r), "algorithm": "Greedy",
                "success_pct": round(res["success_pct"], 2),
                "collection_pct": round(res["collection_pct"], 2),
                "nodes_per_mj": round(res["nodes_per_mj"], 2),
                "mean_distance_km": round(res["mean_distance_km"], 3),
            })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "greedy.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Step 1 Continuous 2D UAV Pilot Scheduler")
    parser.add_argument("--limit", "--workers", dest="limit", type=int, default=12)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument("--map-mode", choices=("continuous", "grid_aligned"), default="continuous")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--worker", nargs=4, metavar=("DRONE", "RADIUS", "ALG", "SEED"))
    global OUT
    args = parser.parse_args()
    OUT = ROOT / "outputs" / "pilot_cont_v21" / args.map_mode / f"s{args.steps}_e{args.eval_every}"

    if args.worker:
        d, r, alg, seed = args.worker
        run_single_job(d, float(r), alg, int(seed), args.steps, args.eval_every, args.map_mode, args.device)
        return

    run_greedy(args.map_mode)
    from uav_cont.config import RADII
    jobs = [(d, int(r), alg, s) for r in RADII for s in (42, 43, 44) for d in ("M4E", "M3E") for alg in ALGS]
    pending = [j for j in jobs if not (OUT / f"{j[0]}_R{j[1]}_{j[2]}_{j[3]}" / "done.json").exists()]
    active = {}
    env_vars = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    while pending or active:
        for j, proc in list(active.items()):
            code = proc.poll()
            if code is not None:
                del active[j]
                if code != 0:
                    print(f"[FAIL] {j} exited with code {code}", flush=True)
                else:
                    print(f"[DONE] {j}", flush=True)
        while pending and len(active) < max(1, args.limit):
            j = pending.pop(0)
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--steps", str(args.steps), "--eval-every", str(args.eval_every),
                "--map-mode", args.map_mode, "--device", args.device,
                "--worker", j[0], str(j[1]), j[2], str(j[3]),
            ]
            active[j] = subprocess.Popen(cmd, env=env_vars)
            print(f"[START] {j} (active={len(active)}, pending={len(pending)})", flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
