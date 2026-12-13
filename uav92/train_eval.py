import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "uav92"

from .display import Progress, Tracks

ALGORITHMS = ('DQN', 'DoubleDQN', 'DuelingDQN', 'PPO', 'Greedy')
DRONES = ('DJI M4E', 'DJI M3E')
from .config import RADII, environment_config
DEFAULT_OUTPUT = Path(f'outputs/uav{environment_config()["coordinate_span_m"]:g}_66d')
SEEDS_RL = (42, 43, 44)
SEEDS_GREEDY = (0,)


def jobs():
    result = []
    for drone in DRONES:
        for radius in RADII:
            for algo in ALGORITHMS:
                seeds = SEEDS_GREEDY if algo == 'Greedy' else SEEDS_RL
                for seed in seeds:
                    result.append((drone, radius, algo, seed))
    return result


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=int, choices=range(len(jobs())), default=None, help='Job index 0..103')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--resume', type=Path, default=None)
    parser.add_argument('--demo', action='store_true', help='Short CPU check, 2 maps')
    return parser.parse_args(argv)


import json
from .training_config import TrainConfig
from .maps import make_map, TEST_SEEDS
from .agents.dqn import DQN
from .agents.double import DoubleDQN
from .agents.dueling import DuelingDQN
from .agents.ppo import PPO
from .baselines import Greedy
from .uav_env import UAVEnv
from .logs import new_run, append_csv, TRAIN, EVAL
from .evaluate import evaluate
from .train_q import train_q
from .train_ppo import train_ppo
from .checkpoint import save, load

def execute(job, output, device="cpu", resume=None, cfg=None, maps=None, *,
            detailed=False, map_ids=None):
    drone, radius, algorithm, seed = job
    cfg = cfg or TrainConfig()
    cfg.validate()
    from dataclasses import asdict
    from uuid import uuid4
    if maps is None:
        maps = [make_map(s) for s in TEST_SEEDS]
        map_ids = TEST_SEEDS
    elif map_ids is None:
        map_ids = range(len(maps))
    identity = dict(drone=drone, radius=radius, algorithm=algorithm, seed=seed)
    meta = dict(identity, config=asdict(cfg), device=device,
                environment=environment_config())
    meta["observation"] = "nearest_first_sign66"
    if algorithm != "Greedy":
        meta["node_scale"] = 20 ** -0.5
        meta["exploration"] = "categorical" if algorithm == "PPO" else "persistent_8"
    env = UAVEnv(drone, radius, seed)
    if algorithm == "Greedy":
        if resume:
            raise ValueError("No checkpoint for greedy baseline")
        agent = Greedy()
    else:
        agent_cls = {a.__name__: a for a in (DQN, DoubleDQN, DuelingDQN, PPO)}[algorithm]
        agent = agent_cls(cfg, seed, device)
    state = load(resume, env, agent, meta) if resume else None
    name = f"{drone}_{radius}_{algorithm}_{seed}_{uuid4().hex[:12]}"
    run_path = new_run(Path(output) / name, dict(meta, resumed_from=str(resume or "")))
    progress = Progress(run_path, cfg, state["step"] if state else 0) if detailed else None
    if progress:
        progress.write(f"{drone} | R={radius} m | {algorithm} | seed={seed} | {device} "
                       f"| 评估地图 {len(maps)} | 任务预算 {env.spec.task_available_energy_j:.0f} J")
        progress.write(f"输出目录 {run_path.resolve()}")
        if algorithm != "Greedy":
            progress.write(f"训练 {cfg.steps} 步，每 {cfg.eval_every} 步评估一次，"
                           f"起始步 {progress.start}")
    result = None

    def measure(final):
        def report(index, info, reward):
            if final or (index + 1) % 10 == 0:
                progress.write(f"评估 {index+1}/{len(maps)} 地图 {map_ids[index]} "
                               f"成功 {int(info['success'])} 采集 {info['collected_nodes']}/20 "
                               f"步数 {info['steps']} 奖励 {reward:.2f} "
                               f"剩余电量 {info['battery_remaining_pct']:.3f}%")
        trace = Tracks(run_path, map_ids, algorithm, seed) if final and detailed else None
        res = evaluate(agent, maps, drone, radius, trace=trace,
                       report=report if progress else None)
        if progress:
            progress.write(f"评估汇总 成功率 {res['success_rate']:.2%} "
                           f"平均采集 {res['collected_nodes']:.2f}/20 "
                           f"平均能耗 {res['total_energy_J']:.2f} J "
                           f"平均剩余电量 {res['battery_remaining_pct']:.3f}% "
                           f"平均奖励 {res['reward']:.2f}")
        return res

    def on_eval(current):
        nonlocal result
        if progress:
            progress.write(f"Epoch {current['step']//cfg.eval_every}/{cfg.steps//cfg.eval_every} "
                           f"开始评估，累计更新 {current['updates']}")
        result = measure(current["step"] == cfg.steps)
        row = dict(step=current["step"], mean_reward=result["reward"],
                   success_rate=result["success_rate"], mean_energy_J=result["total_energy_J"],
                   mean_collected=result["collected_nodes"])
        append_csv(run_path / "train_log.csv", TRAIN, row)
        save(run_path / "latest.pt", env, agent, current, meta)

    if algorithm != "Greedy":
        train = train_ppo if algorithm == "PPO" else train_q
        state = train(env, agent, cfg, seed, on_eval, state, progress=progress)
    if result is None:
        result = measure(True)
    append_csv(run_path / "eval_summary.csv", EVAL, dict(identity, **result))
    result["updates"] = state["updates"] if state else 0
    (run_path / "eval_latest.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    if progress:
        progress.write(f"轨迹图与逐步数据 {(run_path/'trajectories').resolve()}")
        if (run_path / "train_log.csv").exists():
            from .plot_results import plot
            plot([run_path], run_path / "curves")
            progress.write(f"训练曲线 {(run_path/'curves').resolve()}")
    return run_path

def main(argv=None):
    args = parse(argv)
    if args.demo:
        if args.resume:
            raise SystemExit("Demo does not accept --resume")
        import torch
        torch.set_num_threads(1)
        cfg = TrainConfig(steps=1024, eval_every=512, rollout_size=256, mini_batch_size=64,
                          warmup=128, batch_size=64, buffer_size=2048, target_every=256)
        print("CPU 短训演示，仅检查流程，不作为正式实验结果", flush=True)
        print(execute(jobs()[args.run or 0], args.output / "demo", cfg=cfg,
                      maps=[make_map(i) for i in (8000, 8001)], map_ids=(8000, 8001),
                      detailed=True))
        return
    if args.run is None:
        for index, job in enumerate(jobs()):
            print(index, *job)
        return
    job = jobs()[args.run]
    print(execute(job, args.output, args.device, args.resume, detailed=True))

if __name__ == "__main__":
    main()
