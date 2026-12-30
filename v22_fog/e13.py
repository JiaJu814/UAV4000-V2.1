"""V2.2-E13. One frozen polar PPO job. No training on import or report."""
import argparse
from collections import deque
import copy
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from uav_cont.maps import make_map
from . import e12, monitor, queue, replay_checkpoint
from .batch import FlightBatch
from .config import FogConfig, MAPS, WORLD
from .evaluate import _evaluate
from .fog_env import FogEnv
from .learners import PPO
from .maps import MapRegistry, require_open, seed_range
from .metrics import summarize
from .runner import Job

EXPERIMENT = "V2.2-E13"
KEY = "e13-polar-42"
ROOT = queue.HOME / "E13"
PLAN = queue.PROJECT / "experiments/V2.2/E13_polar_pilot"
BASE = "df94941576dacd42a1ea295983f3cecca4da5ef5"
FREEZE = "d1201da9c2be1c03f65fae1cc40db2064e19c707011061a52aed7722399e4a9a"
DEV = seed_range("dev")


def frozen_config(folder=PLAN):
    raw = (folder / "freeze.txt").read_bytes()
    if sha256(raw).hexdigest() != FREEZE:
        raise ValueError("E13 freeze.txt mismatch")
    _, base, plan_line, config_line = raw.decode().splitlines()

    def checked(name, line):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != line.split()[0]:
            raise ValueError(f"E13 freeze mismatch: {name}")
        return data

    checked("plan.md", plan_line)
    spec = json.loads(checked("config.yaml", config_line))
    if (base != BASE or not base.startswith(spec["base"])
            or spec["experiment"] != EXPERIMENT or spec["curriculum"]
            or spec["decoder_sha256"] != sha256(Path(e12.__file__).read_bytes()).hexdigest()
            or (e12.H0, e12.EPS) != (spec["initial_heading_rad"], spec["heading_eps_mps"])):
        raise ValueError("E13 base or E12 decoder mismatch")
    return spec


SPEC = frozen_config()
GATES = SPEC["gates"]


def make_config():
    cfg = FogConfig("bilinear")
    schedule = replace(cfg.network.schedule, steps=160000, eval_every=40000,
                       seeds=(42,), gamma=.995, rollout_size=9600, mini_batch_size=100,
                       update_epochs=5, gae_lambda=.95)
    # Only this instance changes. V22 evaluates between rolls, without flushing PPO.
    object.__setattr__(cfg, "network", replace(cfg.network, schedule=schedule))
    if json.loads(cfg.to_json()) != SPEC["cfg"]:
        raise ValueError("E13 effective configuration drift")
    return cfg


class _Maps:
    """Same registry across train/dev and restore. Match E11's archived FP64 demands."""
    def __init__(self, registry):
        self.registry = registry
        self.manifest = registry.manifest

    def load(self, seed, split):
        if split != "dev":
            return self.registry.load(seed, split)
        seed = require_open(seed, "dev")
        xy = make_map(seed)
        lo, hi = WORLD.service_s
        seconds = np.random.default_rng([seed, MAPS.demand_stream]).random(WORLD.n)
        seconds *= hi - lo
        seconds += lo
        self.registry.check(seed, xy, seconds)
        return xy, seconds


def verify_dev(combined):
    if sha256("".join(combined).encode()).hexdigest() != SPEC["dev_sha256"]:
        raise ValueError("E13 dev50 coordinates/demands mismatch")


def world_action(raw, heading):
    return e12.polar_target(raw, heading) / e12.V


class PolarBatch(FlightBatch):
    def __init__(self, cfg, seed, lanes):
        super().__init__(cfg, seed, lanes)
        self.registry = _Maps(self.registry)
        self.heading = np.full(lanes, e12.H0, dtype=float)

    def step(self, actions):
        # FlightBatch.tick passes the original draw and its logp to PPO.observe.
        if actions.shape != (len(self.envs), 2):
            raise ValueError("expected one raw action pair per lane")
        world = np.stack([world_action(a, h) for a, h in zip(actions.numpy(), self.heading)])
        transition = super().step(torch.from_numpy(world))
        for i, env in enumerate(self.envs):
            self.heading[i] = e12.next_heading(self.heading[i], env.vel)
        if not torch.isfinite(transition.reward).all():
            raise FloatingPointError("nonfinite polar reward")
        return transition

    def tick(self, learner, steps):
        loss, episodes = super().tick(learner, steps)
        for row in episodes:
            self.heading[row["lane"]] = e12.H0
        return loss, episodes

    def snapshot(self):
        return dict(super().snapshot(), heading=self.heading.copy())

    def restore(self, state):
        heading = np.asarray(state.get("heading"), dtype=float)
        if heading.shape != self.heading.shape or not (np.abs(heading) <= math.pi).all():
            raise ValueError("invalid E13 heading snapshot")
        super().restore(state)
        for h, env in zip(heading, self.envs):
            expected = e12.next_heading(h, env.vel) if env.steps else e12.H0
            if not math.isclose(h, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError("heading inconsistent with restored velocity")
        self.heading[:] = heading


class _PolarDev(FogEnv):
    """Only adapts the deterministic actor output and records post-step diagnostics."""
    def reset(self, *, seed):
        self.heading = e12.H0
        self.walls = deque(maxlen=GATES["tail"])
        return super().reset(seed=seed)

    def step(self, action):
        result = super().step(world_action(action, self.heading))
        self.heading = e12.next_heading(self.heading, self.vel)
        info = result[-1]
        self.walls.append(int(info["hit_wall"]))
        if self.steps <= GATES["step"]:
            self.cells450 = info["covered_cells"]
            self.found450 = info["found_nodes"]
        return result

    def marks(self):
        return dict(cells450=self.cells450, cover450=self.cells450 / WORLD.fine**2,
                    found450=self.found450, discovery450=self.found450 / WORLD.n,
                    d20_450=int(self.found450 == WORLD.n), tail_hits=sum(self.walls),
                    tail_steps=len(self.walls), tail_wall_pct=100 * sum(self.walls) / len(self.walls))


def aggregate_gates(rows, metrics):
    n = len(rows)
    found = sum(r["found450"] for r in rows)
    wall_rates = (100 * r["tail_hits"] / r["tail_steps"] for r in rows)
    return dict(cover450=sum(r["cells450"] for r in rows) / (n * WORLD.fine**2),
                discovery450=found / (n * WORLD.n), mean_found450=found / n,
                d20_450=sum(r["found450"] == WORLD.n for r in rows) / n,
                tail_wall_pct=math.fsum(wall_rates) / n,
                win=metrics["win"], full=metrics["full"], n=n)


def validate_polar(actor, dev_ids=DEV, *, registry=None, steps=0, trace=True):
    seeds = [require_open(s, "dev") for s in dev_ids]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct dev maps")
    if not isinstance(registry, _Maps):
        registry = _Maps(registry if registry is not None else MapRegistry())
    with replay_checkpoint.isolated_rng():
        model = copy.deepcopy(actor).cpu().eval().requires_grad_(False)
        envs = [_PolarDev(model.encoder.cfg, split="dev", registry=registry, audit=True)
                for _ in seeds]
        frames = [env.reset(seed=s)[0] for env, s in zip(envs, seeds)]
        if len(seeds) == len(DEV):
            verify_dev(registry.manifest[s].combined for s in DEV)
        result = _evaluate(model, envs, frames, registry.manifest, "normal", trace=trace)
    for row, env in zip(result["rows"], envs):
        row.update(env.marks())
    result.update(steps=steps, gates=aggregate_gates(result["rows"], result["metrics"]))
    return result


@dataclass(frozen=True)
class E13Job(Job):
    cfg: FogConfig = field(default_factory=make_config)

    def __post_init__(self):
        super().__post_init__()
        if (self.cfg != make_config() or self.quick or self.smoke or self.diagnostics
                or (self.algo, self.seed, self.lanes, self.device) !=
                (SPEC["algorithm"], SPEC["seed"], SPEC["lanes"], SPEC["device"])):
            raise ValueError("only the frozen E13 pilot is allowed")

    @property
    def save_motion(self):
        return True

    def identity(self):
        return dict(super().identity(), experiment=EXPERIMENT, base=BASE,
                    action_space=SPEC["action_space"], decoder=SPEC["decoder"],
                    gates=copy.deepcopy(GATES), freeze_sha256=FREEZE,
                    dev_sha256=SPEC["dev_sha256"], max_cu=SPEC["max_cu"])

    def components(self):
        return (PolarBatch(self.cfg, self.seed, self.lanes),
                PPO(self.cfg, self.seed, self.device, self.lanes))

    def evaluate(self, learner, flights, steps):
        return validate_polar(learner.actor, registry=flights.registry, steps=steps)


def decision(g):
    if g["n"] != GATES["n"]:
        raise ValueError("G1/G2 require dev50")
    passed = (g["cover450"] >= GATES["cover450"]
              and g["mean_found450"] >= GATES["mean_found450"]
              and g["d20_450"] >= GATES["d20_450"]
              and g["tail_wall_pct"] < GATES["tail_wall_pct_lt"])
    low, hold, review, cross = GATES["win"]
    win = g["win"]
    if win < low:
        band = "停止"
    elif win <= hold:
        band = "不扩种子"
    elif win < review:
        band = "未定义区间，停止复核"
    elif win < cross:
        band = "复核进步后再议续跑"
    else:
        band = "提议跨种子"
    return dict(G1=passed, G2=band, action=band if passed else "G1 未过，停止",
                auto_continue=False)


def plan():
    if frozen_config() != SPEC:
        raise ValueError("E13 specification changed")
    job = E13Job()
    digest = sha256(monitor.encode(job.identity()).encode()).hexdigest()
    return {KEY: job}, digest


def evidence(root):
    """Only consume the observer's committed history. No weight loading for reports."""
    jobs, digest = plan()
    status = monitor.read(root / "logs/status.json")
    if (not status or status["experiment"] != EXPERIMENT or status["digest"] != digest
            or list(status["jobs"]) != [KEY]):
        raise ValueError("missing or incompatible E13 queue")
    entry = status["jobs"][KEY]
    history = monitor.read(root / "logs" / KEY / "dev.json", [])
    points = jobs[KEY].validation_steps
    if (tuple(r["steps"] for r in history) != points[:len(history)]
            or (status["state"] == "finished" and
                (entry["status"] != "finished" or entry["steps"] != GATES["at"]
                 or len(history) != len(points)))):
        raise ValueError("inconsistent E13 evaluation history")
    records = []
    for item in history:
        rows = item["rows"]
        if [r["map_seed"] for r in rows] != list(DEV):
            raise ValueError("expected ordered dev50")
        verify_dev(r["map_hashes"]["combined"] for r in rows)
        for row in rows:
            if (len(row["path_m"]) != row["steps"] + 1
                    or row["tail_steps"] != min(row["steps"], GATES["tail"])
                    or not 0 <= row["tail_hits"] <= row["tail_steps"]
                    or row["cover450"] != row["cells450"] / WORLD.fine**2
                    or row["discovery450"] != row["found450"] / WORLD.n
                    or row["d20_450"] != int(row["found450"] == WORLD.n)
                    or row["tail_wall_pct"] != 100 * row["tail_hits"] / row["tail_steps"]):
                raise ValueError("E13 invalid trace or gate inputs")
        metrics = summarize(rows)
        gates = aggregate_gates(rows, metrics)
        if metrics != item["metrics"] or gates != item["gates"]:
            raise ValueError("E13 metric mismatch")
        records.append(dict(steps=item["steps"], actor_sha256=item["actor_sha256"],
                            metrics=metrics, gates=gates))
    final = records[-1]["gates"] if status["state"] == "finished" else None
    summary = dict(experiment=EXPERIMENT, job=KEY, digest=digest, state=status["state"],
                   steps=entry["steps"], best_step=entry.get("best_step"), evaluations=records,
                   gates=final, decision=decision(final) if final else None)
    return summary, history, entry


def save_summary(root):
    summary, _, _ = evidence(root)
    monitor.atomic(root / "summary.json", summary)
    monitor.atomic(root / "gates.json", summary["gates"])
    print(monitor.encode(summary), flush=True)
    return summary


def quick_report(root):
    # report.generate dispatches unknown IDs to E01. Reuse its offline UI only.
    from .report import csv_bytes, page

    summary, history, entry = evidence(root)
    raw, seeds = [], []
    for item in history:
        key = dict(job=KEY, steps=item["steps"], seed=42, mode="bilinear")
        seeds.append(dict(key, **item["metrics"], gates=item["gates"],
                          actor_sha256=item["actor_sha256"]))
        for row in item["rows"]:
            raw.append(dict(row, episode_steps=row["steps"], **key))
    curves = monitor.tail(root / "logs" / KEY / "metrics.jsonl", 5000)
    job = dict(validation_steps=[r["steps"] for r in seeds], attempt=entry["attempt"],
               status=entry["status"], steps=entry["steps"], decision=summary["decision"])
    meta = dict(experiment=EXPERIMENT, state=summary["state"], actual=len(raw),
                expected=3 * len(DEV), jobs={KEY: job})
    html = page(dict(meta=meta, raw=raw, seeds=seeds, curves=curves, summary=summary))
    html = html.replace("位置通道对安全成功率的影响", "机体系极坐标先导 · 末段触边用百分数，其他率用比例")
    files = {"report.html": html.encode(), "summary.json": monitor.encode(summary).encode(),
             "dev.json": monitor.encode(history).encode(),
             "curves.csv": csv_bytes(curves, ("job", "attempt", "steps", "reward", "loss", "win", "full"))}
    if raw:
        files["Y_raw.csv"] = csv_bytes(raw, [k for k in raw[0] if k != "path_m"])
        files["seed.csv"] = csv_bytes(seeds, list(seeds[0]))
    for name in ("plan.md", "config.yaml", "freeze.txt"):
        files[name] = (PLAN / name).read_bytes()
    out = root / "reports" / queue.timestamp().replace(":", "-")
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "V2.2-E13_polar_pilot.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            (out / name).write_bytes(data)
            archive.writestr(name, data)
    with ZipFile(bundle) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise IOError("E13 report archive failed verification")
    return out / "report.html", bundle


def budget_reached(root):
    # Hermes owns the provider meter and VM shutdown. Optional cumulative reading.
    file = root / "logs/cu.json"
    if not file.exists():
        return False
    used = monitor.read(file)["used_cu"]
    if type(used) not in (float, int) or not math.isfinite(used) or used < 0:
        raise ValueError("invalid cumulative CU")
    return used >= SPEC["max_cu"]


class PolarObserver(queue.Observer):
    def pulse(self):
        from http.client import HTTPConnection
        from urllib.parse import urlsplit

        if budget_reached(self.root) and not self.rules.pause:
            self.rules.warn("cu_limit", SPEC["max_cu"], True)
        for name in ("web", "tensorboard"):
            url = urlsplit(self.state[name])
            conn = HTTPConnection(url.hostname, url.port, timeout=2)
            try:
                conn.request("GET", url.path or "/")
                with conn.getresponse() as response:
                    if response.status >= 400:
                        raise RuntimeError(f"{name} HTTP {response.status}")
                    response.read()
            finally:
                conn.close()
        super().pulse()


def train(root, *, authorized, cloud, resume):
    if not (authorized and cloud):
        raise PermissionError("E13 requires --authorized --cloud")
    queue.require_cloud_linux()
    queue.check_cloud_cuda(torch)
    jobs, digest = plan()
    with queue.exclusive():
        if budget_reached(root):
            raise RuntimeError("E13 CU limit reached")
        if resume:
            folder = root / "checkpoints" / KEY
            state = monitor.read(root / "logs/status.json", {})
            if (state.get("experiment") != EXPERIMENT or state.get("digest") != digest
                    or state.get("state") == "finished"):
                raise ValueError("no matching unfinished E13 queue")
            # E13 stops on checksum failure instead of silently rolling back.
            replay_checkpoint.read_file(folder / "resume.pt", jobs[KEY].identity())
        maps = _Maps(MapRegistry())
        for seed in DEV:
            maps.load(seed, "dev")
        verify_dev(maps.manifest[s].combined for s in DEV)
        torch.set_num_threads(1)
        tb, writer = monitor.tensorboard(root)
        with monitor.live(root, 8765) as web:
            if web != "http://127.0.0.1:8765/":
                raise RuntimeError("E13 monitor port 8765 unavailable")
            queue.dispatch(root, jobs, digest, resume=resume, expand=False, quick=False,
                           writer_cls=writer, urls=dict(web=web, tensorboard=tb),
                           experiment=EXPERIMENT, observer_cls=PolarObserver)
        if save_summary(root)["state"] != "finished":
            raise SystemExit(3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=EXPERIMENT, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    launch = subs.add_parser("train", allow_abbrev=False)
    for flag in ("authorized", "cloud", "resume"):
        launch.add_argument("--" + flag, action="store_true")
    report = subs.add_parser("report")
    report.add_argument("--quick", action="store_true", help="仅从已提交的开发评估生成离线报告")
    for sub in (launch, report, subs.add_parser("stop")):
        sub.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.action == "report":
        print(*quick_report(args.out), sep="\n")
    elif args.action == "stop":
        queue.request_stop(args.out)
    else:
        train(args.out, authorized=args.authorized, cloud=args.cloud, resume=args.resume)


if __name__ == "__main__":
    main()
