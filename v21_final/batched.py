"""V2.1 output and validation protocol for the shared batched trainer."""
from dataclasses import asdict
import json
import os
import shutil
import time

import torch

from uav_cont.training_config import ContinuousTrainConfig
from uav_runtime.runner import run_job
from .checkpoint import sha
from .policies import policy
from .training import run, status, write


DEFAULT_LANES = {"PPO": 16, "SAC": 8}
DEV_MAPS = range(3000, 3020)


def training_plan(algo, drone, radius, seed, checks, device="cuda", lanes=None):
    if lanes is None:
        lanes = DEFAULT_LANES[algo]
    cfg = ContinuousTrainConfig(steps=checks[-1], eval_every=checks[0])
    cfg.validate()
    if sorted(set(checks)) != list(checks):
        raise ValueError("Validation steps must be strictly increasing")
    job = dict(schema=1, task="v21_train_frame_dense", algo=algo, drone=drone,
               radius_m=radius, seed=seed, device=device, lanes=lanes,
               checks=list(checks), config=asdict(cfg))
    return json.loads(json.dumps(job)), cfg


def _copy_weight(src, dst, digest):
    tmp = dst.with_suffix(".part")
    shutil.copyfile(src, tmp)
    if sha(tmp) != digest:
        raise ValueError(f"Weight hash mismatch: {src.name}")
    os.replace(tmp, dst)


class TrainingOutput:
    """Keep archive-compatible inference weights separate from training snapshots."""

    def __init__(self, folder, job):
        self.folder = folder
        self.job = job
        self.method = "FrameDense" if job["algo"] == "PPO" else job["algo"]
        self.curve = []
        self.eval_seconds = 0.0

    def start(self, meta, source):
        self.started = time.perf_counter()
        j = self.job
        write(self.folder / "config.json", dict(
            method=self.method, d=j["drone"], r=j["radius_m"], seed=j["seed"],
            checks=j["checks"], cfg=j["config"], device=j["device"], envs=j["lanes"],
            eval_device="cpu", gpu=meta["gpu"], torch=meta["torch"], backend="uav_runtime"))
        step = meta["start_step"]
        if source is not None:
            self._carry_forward(source, step)
        self.progress(step, "训练")

    def _carry_forward(self, source, step):
        # Only inherit evidence committed before the saved training state.
        loss = source / "loss.csv"
        if loss.exists():
            with loss.open(encoding="utf8") as src, (self.folder / loss.name).open("x", encoding="utf8") as dst:
                for line in src:
                    if int(line.split(",", 1)[0]) <= step:
                        dst.write(line)
        for k in self.job["checks"]:
            if k > step:
                break
            src = source / str(k)
            record = json.loads((src / "validation.json").read_text(encoding="utf8"))
            _copy_weight(source / f"{k}.pt", self.folder / f"{k}.pt", record["sha256"])
            dest = self.folder / str(k)
            dest.mkdir()
            rows = json.loads((src / "rows.json").read_text(encoding="utf8"))
            for row in rows:
                name = f"{int(row['m'])}.npz"
                shutil.copyfile(src / name, dest / name)
                row["file"] = (dest / name).as_posix()
            write(dest / "rows.json", rows)
            self._summarize(k, rows, record["sha256"])

    def progress(self, step, phase):
        status(self.folder, phase=phase, step=step, total=self.job["config"]["steps"],
               seconds=round(time.perf_counter() - self.started), eval_s=round(self.eval_seconds))

    def record_loss(self, step, loss, learner):
        if self.method == "FrameDense":
            extra = learner.agent.actor.log_std.detach().cpu().tolist()
        else:
            # A 16-lane batch can straddle a 1000-step reporting boundary.
            # Keep the loss at that exact update, not an average over the batch.
            boundary = step // 1000 * 1000
            offset = (step - boundary) // learner.agent.cfg.train_freq
            loss = learner.last_losses[-1 - offset]
            step, extra = boundary, []
        with (self.folder / "loss.csv").open("a", encoding="utf8") as f:
            print(step, loss, *extra, sep=",", file=f)

    def validate(self, step, agent):
        j = self.job
        self.progress(step, "验证")
        start = time.perf_counter()
        path = self.folder / f"{step}.pt"
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            torch.save(agent.state_dict(), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        actor = policy(j["algo"], path, j["radius_m"], j["seed"])
        rows = run(self.folder, j["drone"], j["radius_m"], j["seed"], self.method,
                   step, actor, maps=DEV_MAPS, callback=lambda _: self.progress(step, "验证"))
        result = self._summarize(step, rows, sha(path))
        self.eval_seconds += time.perf_counter() - start
        print(f"{j['algo']} seed={j['seed']} step={step} dev "
              f"full={result['full']}/{result['n']} success={result['win']}/{result['n']} "
              f"mean_collection={result['collection_pct']:.2f}%", flush=True)
        return result

    def _summarize(self, step, rows, digest):
        j = self.job
        if sorted(row["m"] for row in rows) != list(DEV_MAPS) or any(
            (row["d"], row["r"], row["s"], row["a"], row["k"]) !=
            (j["drone"], j["radius_m"], j["seed"], self.method, step) for row in rows
        ):
            raise ValueError("Development maps or training condition mismatch")
        score = dict(k=step, n=len(rows), full=sum(r["full"] for r in rows),
                     win=sum(r["succ"] for r in rows), sha256=digest,
                     collection_pct=sum(r["C"] for r in rows) / len(rows))
        write(self.folder / str(step) / "validation.json", score)
        self.curve.append(score)
        best = max(self.curve, key=lambda x: (x["win"], x["full"], x["k"]))
        if best is score:
            _copy_weight(self.folder / f"{step}.pt", self.folder / "best.pt", digest)
        write(self.folder / "selection.json", dict(
            method=self.method, d=j["drone"], r=j["radius_m"], seed=j["seed"],
            maps=[DEV_MAPS.start, DEV_MAPS.stop - 1], curves=self.curve, **best))
        if step == j["checks"][-1]:
            _copy_weight(self.folder / f"{step}.pt", self.folder / "final.pt", digest)
        return score


def train_batched(folder, algo, drone, radius, seed, checks, *, device="cuda", lanes=None, from_run=None):
    job, cfg = training_plan(algo, drone, radius, seed, checks, device, lanes)
    output = TrainingOutput(folder, job)
    run_job(job, cfg, folder, from_run, output=output)
