"""Portable, single-job engineering benchmark. No automatic training at import."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from uav_cont.training_config import ContinuousTrainConfig
from .runner import expected_updates, run_job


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


def main():
    args = parse()
    job, cfg = plan(args)
    if args.mode == "plan":
        print(json.dumps(dict(job=job, expected_updates=expected_updates(cfg.steps, args.algo, cfg)),
                         indent=2))
        return
    run_job(job, cfg, args.out, args.from_run)


if __name__ == "__main__":
    main()
