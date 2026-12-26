"""Single job core. The queue supplies optional monitoring callbacks."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .batch import FlightBatch
from .config import FIRST_ARMS, FogConfig
from .evaluate import validate
from .learners import PPO, SAC, expected_updates
from .maps import seed_range
from .metrics import paired_maps, summarize
from .networks import weight_hash
from . import replay_checkpoint as checkpoint


@dataclass(frozen=True)
class Job:
    cfg: FogConfig
    algo: str = "PPO"
    seed: int = 42
    device: str = "cuda"
    lanes: int = 0
    smoke: bool = False
    diagnostics: bool = False
    quick: bool = False

    def __post_init__(self):
        if self.cfg.world.obs_dim == 99 and self.algo != "PPO":
            raise ValueError("E06 only supports PPO")
        if self.quick and (self.smoke or self.diagnostics):
            raise ValueError("quick runs one normal dev evaluation only")
        if self.algo not in ("PPO", "SAC") or self.device not in ("cuda", "cpu"):
            raise ValueError("unknown learner or device")
        if self.cfg.horizon != 600:
            raise ValueError("800-step sensitivity is restricted to P0")
        if not self.lanes:
            n = self.cfg.network
            object.__setattr__(self, "lanes", n.ppo_lanes if self.algo == "PPO" else n.sac_lanes)
        if self.lanes not in (1, 8, 16) or self.seed < 0:
            raise ValueError("invalid lane count or seed")

    @property
    def budget(self):
        return 12000 if self.smoke or self.quick else self.cfg.network.schedule.steps

    @property
    def validation_steps(self):
        if self.smoke:
            return ()
        return (self.budget,) if self.quick else self.cfg.network.checkpoints

    def components(self):
        flights = FlightBatch(self.cfg, self.seed, self.lanes)
        learner = (PPO if self.algo == "PPO" else SAC)(self.cfg, self.seed, self.device, self.lanes)
        return flights, learner

    def evaluate(self, learner, flights, steps):
        return _validation(self, learner, flights, steps)

    @property
    def save_motion(self):
        return self.cfg.world.obs_dim == 99

    def identity(self):
        config = self.cfg.to_json()
        identity = dict(task="fog_world", algo=self.algo, config=config,
                        config_sha256=sha256(config.encode()).hexdigest(),
                        seed=self.seed, device=self.device, lanes=self.lanes, budget=self.budget,
                        diagnostics=self.diagnostics, smoke=self.smoke, assistance=self.cfg.world.assistance)
        if self.quick:  # Preserve the existing formal and benchmark identities.
            identity["quick"] = True
        return identity


def tier1_jobs():
    return [Job(FogConfig(mode), seed=s) for mode, s in product(FIRST_ARMS, (42, 43, 44))]


def main_jobs(mode):
    return [Job(FogConfig(mode, r, d), algo, s) for algo, d, r, s in product(
        ("PPO", "SAC"), ("DJI M3E", "DJI M4E"), (600, 800), (42, 43, 44))]


def evaluation_due(job, steps):
    return steps in job.validation_steps


def selection_key(record):
    return record["metrics"]["win"], record["metrics"]["full"], record["steps"]


def _actor_packet(learner, flights, steps, metrics):
    return dict(steps=steps, actor=learner.actor.state_dict(), metrics=metrics,
                actor_sha256=weight_hash(learner.actor),
                map_hashes={m: tuple(h) for m, h in flights.registry.manifest.items()})


def _validation(job, learner, flights, steps):
    actor = learner.actor
    result = validate(actor, seed_range("dev"), registry=flights.registry,
                      trace=job.quick or job.diagnostics or job.cfg.world.obs_dim==99)
    result["steps"] = steps
    if job.diagnostics:
        for key in ("zero", "shuffle"):
            probe = validate(actor, registry=flights.registry, intervention=key)
            probe["pairs"] = paired_maps(result["rows"], probe["rows"])
            probe["drop_pp"] = 100 * (result["metrics"]["win"] - probe["metrics"]["win"])
            result[key] = probe
    return result


def run_job(job, folder, *, resume=False, until=None, stop_requested=None, observer=None):
    """Stop only at a complete tick. Resume in the same job directory with a fresh log.

    Each attempt starts with its parent log and last committed step. Ignore records
    beyond that boundary in the parent if recovering after an interrupted write.
    """
    folder = Path(folder)
    identity = job.identity()
    limit = job.budget if until is None else until
    if type(limit) is not int or not 0 < limit <= job.budget or limit % job.lanes:
        raise ValueError("invalid tick boundary")
    if job.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "config.json").write_bytes(identity["config"].encode())
        (folder / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf8")
    random.seed(job.seed)
    np.random.seed(job.seed)
    if job.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    flights, learner = job.components()
    steps, history, rows = 0, [], []
    source = parent = None
    if resume:
        state, source = checkpoint.restore(folder, identity)
        steps = state["steps"]
        if not 0 <= steps < limit or steps % job.lanes:
            raise ValueError("completed job or invalid resume point")
        history, rows = state["validation"], state["episodes"]
        expected = [k for k in job.validation_steps if k <= steps]
        if [r["steps"] for r in history] != expected:
            raise ValueError("inconsistent validation history")
        parent = state["log"]
        flights.restore(state["flights"])
        learner.restore(state["learner"], steps)
        if observer and "motion" in state:
            observer.rules.restore(state["motion"])
        checkpoint.restore_rng(state["rng"])
        del state
        if history:
            best = max(history, key=selection_key)
            packet = checkpoint.read_file(folder / f"{best['steps']}.pt", identity, "actor")
            if packet["actor_sha256"] != best["actor_sha256"]:
                raise ValueError("validation and numeric actor snapshot differ")
            checkpoint.save(folder, identity, packet, "best.pt")

    started = time.perf_counter()
    initial = steps
    log = folder / f"attempt-{time.time_ns()}.jsonl"
    with log.open("x", encoding="utf8") as stream:
        def emit(event, **fields):
            record = dict(event=event, steps=steps, updates=learner.updates, **fields)
            stream.write(json.dumps(record, allow_nan=False, default=_scalar) + "\n")
            stream.flush()
            if observer is not None:
                observer.event(record)

        emit("start", parent=parent, source=source, identity=identity,
             replay_device="cpu" if job.algo == "SAC" else None,
             network_hashes={k: weight_hash(getattr(learner, k)) for k in learner.parts
                             if isinstance(getattr(learner, k), torch.nn.Module)})
        if observer is not None:
            observer.recovered(history)
        while steps < limit:
            loss, finished = flights.tick(learner, steps)
            steps += job.lanes
            if job.quick and job.cfg.world.obs_dim==99 and steps==8016:
                probe = [sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                         for t in (*learner.pending[0],*flights.frame)]
                (folder/'tick8016.json').write_text(json.dumps(probe),encoding='utf8')
            if observer is not None:
                observer.tick(steps, flights.envs)
            if learner.updates != expected_updates(steps, job.algo, learner.cfg):
                raise RuntimeError("optimizer schedule drift")
            if loss is not None:
                if any(v is not None and not math.isfinite(v) for v in loss.values()):
                    raise FloatingPointError(f"nonfinite metric at {steps}")
                emit("update", **loss)
            if finished:
                rows.extend(finished)
                emit("episodes", rows=finished)
            if evaluation_due(job, steps):
                if observer is not None:
                    observer.phase("validation")
                record = job.evaluate(learner, flights, steps)
                history.append(record)
                emit("validation", record=record)
                packet = _actor_packet(learner, flights, steps, record["metrics"])
                checkpoint.save(folder, identity, packet, f"{steps}.pt")
                if max(history, key=selection_key) is record:
                    checkpoint.save(folder, identity, packet, "best.pt")
                if observer is not None:
                    observer.phase("training")
            stop = steps == limit or (stop_requested is not None and stop_requested())
            if steps == job.budget:
                metrics = history[-1]["metrics"] if history else None
                checkpoint.save(folder, identity, _actor_packet(learner, flights, steps, metrics),
                                "final.pt")
            if stop or steps % 10000 == 0:
                status = "finished" if steps == job.budget else ("paused" if stop else "running")
                checkpoint.save(folder, identity, dict(
                    **({"motion":observer.rules.snapshot()} if observer and job.save_motion else {}),
                    steps=steps, learner=learner.snapshot(), flights=flights.snapshot(),
                    validation=history, episodes=rows, rng=checkpoint.rng_state(),
                    status=status, log=log.name))
                report = dict(status=status, exposure=dict(flights.pool.exposure),
                              training=summarize(rows) if rows else None,
                              peak_cuda_bytes=(torch.cuda.max_memory_allocated()
                                               if job.device == "cuda" else None),
                              steps_s=(steps - initial) / (time.perf_counter() - started))
                emit("checkpoint", **report)
                if observer is not None:
                    observer.committed(history)
                if stop:
                    return dict(report, steps=steps, updates=learner.updates,
                                validation=history, actor_sha256=weight_hash(learner.actor))


def _scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def smoke(folder, lanes=(1, 8, 16), device="cuda"):
    """Separate short jobs, interrupt inside a roll and after SAC warmup."""
    for algo, n in product(("PPO", "SAC"), lanes):
        job = Job(FogConfig("bilinear"), algo, device=device, lanes=n, smoke=True)
        dest = Path(folder) / f"{algo}-{device}-{n}"
        run_job(job, dest, until=11008)
        result = run_job(job, dest, resume=True)
        yield dict(algo=algo, lanes=n, **result)
