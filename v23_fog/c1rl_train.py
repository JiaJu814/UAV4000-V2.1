"""Single E140 job. CPU is restricted to an engineering smoke run, never dev."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from v22_fog import monitor, replay_checkpoint as cp
from v22_fog.config import FogConfig
from v22_fog.maps import MapRegistry, TrainingPool
from .c1rl import CFG, DOC, Control, Policy, inputs, update
from .c1rl_eval import evaluate
from .checkpoint import snapshot, _hydrate, identity
from .precheck137 import sweep
from .public import PublicEnv


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    root = DOC.parents[2]
    for name in ("freeze.txt", "sources.sha256"):
        lines = (DOC/name).read_text(encoding="utf8").splitlines()
        for line in lines[int(name == "freeze.txt"):]:
            expected, rel = line.split(maxsplit=1)
            if digest(root/rel) != expected:
                raise ValueError(f"freeze mismatch: {rel}")
    cfg = FogConfig("bilinear")
    for obj, keys in ((cfg, ("drone", "radius_m", "horizon")),
                      (cfg.world, ("span_m", "dt_s", "interval_m", "window_s")),
                      (cfg.maps, ("permutation_stream", "demand_stream"))):
        if any(getattr(obj, k) != CFG[k] for k in keys):
            raise ValueError("mission drift")
    if (cfg.world.n != CFG["nodes"] or list(cfg.maps.train) != CFG["train"]
            or list(cfg.maps.dev) != CFG["dev"]):
        raise ValueError("split drift")


def budget(device, steps, lanes):
    if device == "cpu":
        if not (1 <= lanes <= 2 and 2*lanes <= steps <= CFG["smoke_max"] and steps % lanes == 0):
            raise ValueError("CPU smoke only: 1-2 lanes, 2+ ticks, <=64 total steps")
        return min(steps, 24*lanes)
    if device != "cuda" or (steps, lanes) != (CFG["steps"], CFG["lanes"]):
        raise ValueError("only frozen T4 job allowed")
    return CFG["rollout"]


def hardware(device, out):
    info = dict(python=platform.python_version(), os=platform.system(), torch=str(torch.__version__),
                numpy=np.__version__, cuda=torch.version.cuda, cpu=os.cpu_count(),
                threads=torch.get_num_threads(), disk_free=shutil.disk_usage(out).free,
                device=device, pid=os.getpid(), command=sys.argv[1:])
    if device == "cuda":
        if (platform.system() != "Linux" or not torch.cuda.is_available()
                or "T4" not in torch.cuda.get_device_name(0).split()):
            raise RuntimeError("Linux CUDA T4 required; no fallback")
        torch.cuda.reset_peak_memory_stats()
        info.update(gpu=torch.cuda.get_device_name(0), vram_free=torch.cuda.mem_get_info()[0],
                    vram=torch.cuda.mem_get_info()[1],
                    ram=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES"),
                    driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                    "--format=csv,noheader"], text=True).strip())
        if info["vram_free"] < 512*1024**2 or info["disk_free"] < 256*1024**2:
            raise RuntimeError("insufficient GPU memory or disk space")
    return info


class Job:
    def __init__(self, device, lanes, path):
        self.device, self.path = device, path
        self.pool = TrainingPool(CFG["seed"])
        self.registry = MapRegistry()
        self.envs = [PublicEnv(split="train", sigma=CFG["sigma"]) for _ in range(lanes)]
        self.frames, self.controls = [None]*lanes, [None]*lanes
        self.totals = [0.]*lanes
        self.steps = self.updates = self.active = 0
        self.delta = 0.
        self.model = Policy().to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=CFG["lr"])

    def reset(self, ids):
        for i, seed in self.pool.assign(ids).items():
            env = self.envs[i]
            env._plant.registry = self.registry
            self.frames[i] = env.reset(seed=seed)
            self.controls[i] = Control(self.path)
            self.totals[i] = 0.

    def state(self):
        flights = [(identity(e._plant), snapshot(e), c.state())
                   for e, c in zip(self.envs, self.controls, strict=True)]
        return dict(steps=self.steps, updates=self.updates, active=self.active, delta=self.delta,
                    weights=self.model.state_dict(), opt=self.opt.state_dict(),
                    count=self.pool.global_ep_idx, totals=self.totals, flights=flights, rng=cp.rng_state())

    def restore(self, state):
        n = len(self.envs)
        if len(state["flights"]) != n or not n <= state["count"] <= n+state["steps"]:
            raise ValueError("bad lane count")
        for _ in range(state["count"]):
            self.registry.load(self.pool.assign([0])[0], "train")
        for i, (key, data, ctrl) in enumerate(state["flights"]):
            env = self.envs[i]
            env._plant.registry = self.registry
            if key["seed"] not in self.registry.manifest:
                raise ValueError("map outside training prefix")
            env.reset(seed=key["seed"])
            if key != identity(env._plant):
                raise ValueError("map identity changed")
            self.frames[i] = _hydrate(env, data, "E140")[1]
            self.controls[i] = Control(self.path)
            self.controls[i].restore(ctrl)
        self.model.load_state_dict(state["weights"])
        self.opt.load_state_dict(state["opt"])
        self.steps, self.updates = state["steps"], state["updates"]
        self.totals, self.active, self.delta = state["totals"], state["active"], state["delta"]
        cp.restore_rng(state["rng"])

    def tick(self):
        x = inputs(self.frames, self.controls, self.device)
        z, lp, v = self.model.act(x, sample=True)
        transitions, done, episodes = [], [], []
        for i, latent in enumerate(z.tolist()):
            u, mode = self.controls[i].decide(self.frames[i], latent)
            self.frames[i], r, term, trunc = self.envs[i].step(u)
            if not math.isfinite(r):
                raise FloatingPointError("nonfinite D04 reward")
            transitions.append((r, term, trunc, mode == "rl"))
            self.totals[i] += r
            if term or trunc:
                p = self.envs[i]._plant
                episodes.append(dict(lane=i, seed=p.map_seed, length=p.steps, reason=p.reason,
                                     return_d04=self.totals[i], waits=self.controls[i].waits))
                done.append(i)
        self.steps += len(self.envs)
        self.reset(done)
        fields = [torch.tensor(t, device=self.device) for t in zip(*transitions)]
        return (*x, z, lp, v, *fields), episodes

    def window(self, count):
        rows, episodes = [], []
        for _ in range(count//len(self.envs)):
            row, ended = self.tick()
            rows.append(row)
            episodes.extend(ended)
        with torch.no_grad():
            last = self.model(inputs(self.frames, self.controls, self.device))[2]
        stats = update(self.model, self.opt, rows, last, min(CFG["batch"], count))
        self.updates += stats["updates"]
        self.active += stats["rl_steps"]
        self.delta += stats["mean_head_delta"]
        return dict(**stats, total_updates=self.updates, episodes=episodes)


def run(args, out, log):
    roll = budget(args.device, args.steps, args.lanes)
    verify()
    torch.set_num_threads(CFG["threads"])
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    hw = hardware(args.device, out)
    key = dict(id=CFG["id"], source=digest(DOC/"sources.sha256"), freeze=digest(DOC/"freeze.txt"),
               device=args.device, lanes=args.lanes, steps=args.steps, roll=roll, seed=CFG["seed"],
               runtime=[hw[k] for k in ("python", "torch", "numpy", "cuda")])
    log("start", hardware=hw, identity=key)
    path = sweep()
    job = Job(args.device, args.lanes, path)
    if args.resume:
        state = cp.read_file(out/"resume.pt", key)
        if (not 0 < state["steps"] <= args.steps
                or (state["steps"] != args.steps and state["steps"] % roll)):
            raise ValueError("invalid resume step")
        job.restore(state)
        log("restored", steps=job.steps, updates=job.updates)
    else:
        job.reset(range(args.lanes))
    while job.steps < args.steps:
        start = time.perf_counter()
        count = min(roll, args.steps-job.steps)
        stats = job.window(count)
        seconds = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
        log("update", steps=job.steps, seconds=seconds, steps_s=count/seconds, peak_cuda_bytes=peak, **stats)
        saved = cp.save(out, key, job.state())
        log("saved", steps=job.steps, sha256=digest(saved))
        if (out/"STOP").exists() or (args.pause_first and job.steps < args.steps):
            log("paused", steps=job.steps)
            return
    final = cp.save(out, key, dict(weights=job.model.state_dict(), steps=job.steps), "final.pt")
    job.model.load_state_dict(cp.read_file(final, key, "actor")["weights"])
    log("final", steps=job.steps, sha256=digest(final), rl_steps=job.active,
        mean_head_path=job.delta, signal=bool(job.active and job.delta > 0))
    if args.device == "cuda":
        if job.updates != 1200:
            raise ValueError("wrong optimizer count")
        summary = evaluate(job.model, job.registry, path, out, log)
        log("dev50", **summary, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    monitor.atomic(out/"maps.json", {s: h._asdict() for s, h in job.registry.manifest.items()})
    log("finished", steps=job.steps, evaluated=50 if args.device == "cuda" else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--steps", type=int, default=CFG["steps"])
    parser.add_argument("--lanes", type=int, default=CFG["lanes"])
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--pause-first", action="store_true")
    args = parser.parse_args()
    budget(args.device, args.steps, args.lanes)
    out = args.out
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    with (out/"job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/"STOP").exists() or monitor.read(out/"status.json", {}).get("event") == "finished":
            raise RuntimeError("stop requested or job already complete")
        start = time.perf_counter()

        def log(event, **details):
            row = dict(event=event, timestamp=time.time(), wall_s=time.perf_counter()-start, **details)
            monitor.append(out/"metrics.jsonl", row)
            monitor.atomic(out/"status.json", row)
            print(monitor.encode(row), flush=True)

        try:
            run(args, out, log)
        except BaseException as exc:
            log("error", detail=repr(exc))
            raise


if __name__ == "__main__":
    main()
