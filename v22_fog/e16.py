"""V2.2-E16. E13 polar PPO with the original short rollout schedule."""
import argparse
import copy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from . import e13, monitor, queue, replay_checkpoint
from .config import FogConfig, WORLD
from .e13 import (DEV, _Maps, aggregate_gates, budget_reached, decision,
                  validate_polar, verify_dev)
from .learners import PPO
from .maps import MapRegistry
from .metrics import summarize
from .runner import Job

EXPERIMENT = "V2.2-E16"
KEY = "e16-polar-42"
ROOT = queue.HOME / "E16"
PLAN = queue.PROJECT / "experiments/V2.2/E16_polar_short_gae"
BASE = "ac40f291bce3dec1480fccb5ff528f200d89a505"
FREEZE = "7808562229bec0dad11a9d49bcac3031619d73307411c3809f59a5eb3b76e6d6"


def frozen_config(folder=PLAN):
    """Resolve E13 defaults. Only gamma and rollout_size change numerically."""
    raw = (folder / "freeze.txt").read_bytes()
    if sha256(raw).hexdigest() != FREEZE:
        raise ValueError("E16 freeze.txt mismatch")
    _, base, plan_line, config_line = raw.decode().splitlines()

    def checked(name, line):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != line.split()[0]:
            raise ValueError(f"E16 freeze mismatch: {name}")
        return data

    checked("plan.md", plan_line)
    spec = json.loads(checked("config.yaml", config_line))
    parent = (PLAN / spec["inherit_cfg"]).resolve()
    if (base != BASE or parent != e13.PLAN / "config.yaml"
            or sha256(parent.read_bytes()).hexdigest() != spec["inherit_sha256"]):
        raise ValueError("E16 base or E13 source mismatch")

    # e13.frozen_config returns a fresh tree and verifies E12's decoder hash.
    expected = e13.frozen_config()
    expected.update(experiment=EXPERIMENT, base=BASE[:7], inherit_cfg=spec["inherit_cfg"],
                    inherit_sha256=spec["inherit_sha256"])
    expected["cfg"]["network"]["schedule"].update(gamma=.99, rollout_size=2000)

    def check(fields, source):
        for key, value in fields.items():
            if key not in source:
                raise ValueError(f"unknown E16 field: {key}")
            if isinstance(value, dict):
                check(value, source[key])
            elif value != source[key]:
                raise ValueError(f"E16 configuration drift: {key}")

    check(spec, expected)
    return expected


SPEC = frozen_config()
GATES = SPEC["gates"]


def make_config():
    cfg = e13.make_config()
    # FogConfig.network is init=False. Replace only this instance's network.
    schedule = replace(cfg.network.schedule, gamma=.99, rollout_size=2000,
                       gae_lambda=.95, mini_batch_size=100, update_epochs=5)
    schedule.validate()
    object.__setattr__(cfg, "network", replace(cfg.network, schedule=schedule))
    if json.loads(cfg.to_json()) != SPEC["cfg"]:
        raise ValueError("E16 effective configuration drift")
    return cfg


@dataclass(frozen=True)
class E16Job(Job):
    cfg: FogConfig = field(default_factory=make_config)

    def __post_init__(self):
        super().__post_init__()
        if (json.loads(self.cfg.to_json()) != SPEC["cfg"] or self.quick or self.smoke
                or self.diagnostics or (self.algo, self.seed, self.lanes, self.device) !=
                (SPEC["algorithm"], SPEC["seed"], SPEC["lanes"], SPEC["device"])):
            raise ValueError("only the frozen E16 pilot is allowed")

    @property
    def save_motion(self):
        return True

    def identity(self):
        return dict(super().identity(), experiment=EXPERIMENT, base=BASE,
                    action_space=SPEC["action_space"], decoder=SPEC["decoder"],
                    gates=copy.deepcopy(GATES), freeze_sha256=FREEZE,
                    dev_sha256=SPEC["dev_sha256"], max_cu=SPEC["max_cu"])

    def components(self):
        return (e13.PolarBatch(self.cfg, self.seed, self.lanes),
                PPO(self.cfg, self.seed, self.device, self.lanes))

    def evaluate(self, learner, flights, steps):
        return validate_polar(learner.actor, registry=flights.registry, steps=steps)


def plan():
    if frozen_config() != SPEC:
        raise ValueError("E16 specification changed")
    job = E16Job()
    return {KEY: job}, sha256(monitor.encode(job.identity()).encode()).hexdigest()


def _status(root, digest):
    state = monitor.read(root / "logs/status.json", {})
    if (state.get("experiment") != EXPERIMENT or state.get("digest") != digest
            or list(state.get("jobs", {})) != [KEY]):
        raise ValueError("missing or incompatible E16 queue")
    return state


def _verified_record(item):
    rows = item["rows"]
    if [r["map_seed"] for r in rows] != list(DEV):
        raise ValueError("expected ordered dev50")
    verify_dev(r["map_hashes"]["combined"] for r in rows)
    for row in rows:
        steps = row["steps"]
        if (not 1 <= steps <= SPEC["cfg"]["horizon"] or len(row["path_m"]) != steps + 1
                or row["tail_steps"] != min(steps, GATES["tail"])
                or not 0 <= row["tail_hits"] <= row["tail_steps"]
                or not 0 <= row["cells450"] <= row["covered_cells"] <= WORLD.fine**2
                or not 0 <= row["found450"] <= row["found_nodes"] <= WORLD.n
                or (steps <= GATES["step"] and (row["cells450"], row["found450"])
                    != (row["covered_cells"], row["found_nodes"]))
                or row["cover450"] != row["cells450"] / WORLD.fine**2
                or row["discovery450"] != row["found450"] / WORLD.n
                or row["d20_450"] != int(row["found450"] == WORLD.n)
                or row["tail_wall_pct"] != 100 * row["tail_hits"] / row["tail_steps"]):
            raise ValueError("E16 invalid trace or gate inputs")
    metrics = summarize(rows)
    gates = aggregate_gates(rows, metrics)
    if metrics != item["metrics"] or gates != item["gates"]:
        raise ValueError("E16 metric mismatch")
    return dict(steps=item["steps"], actor_sha256=item["actor_sha256"],
                metrics=metrics, gates=gates)


def evidence(root):
    jobs, digest = plan()
    state = _status(root, digest)
    entry = state["jobs"][KEY]
    history = monitor.read(root / "logs" / KEY / "dev.json", [])
    points = jobs[KEY].validation_steps
    finished = state["state"] == "finished"
    if (tuple(r["steps"] for r in history) != points[:len(history)]
            or (finished and (entry["status"] != "finished" or entry["steps"] != GATES["at"]
                              or len(history) != len(points)))):
        raise ValueError("inconsistent E16 evaluation history")
    records = [_verified_record(item) for item in history]
    final = records[-1]["gates"] if finished else None
    summary = dict(experiment=EXPERIMENT, job=KEY, digest=digest, state=state["state"],
                   steps=entry["steps"], best_step=entry.get("best_step"), evaluations=records,
                   gates=final, decision=decision(final) if final else None)
    return summary, history, entry


def save_summary(root, summary=None):
    if summary is None:
        summary, _, _ = evidence(root)
    monitor.atomic(root / "summary.json", summary)
    monitor.atomic(root / "gates.json", summary["gates"])
    return summary


def quick_report(root):
    """Build only from committed dev logs, including incomplete and failed runs."""
    from .report import csv_bytes, page

    summary, history, entry = evidence(root)
    save_summary(root, summary)
    raw, seeds = [], []
    for item in history:
        key = dict(job=KEY, steps=item["steps"], seed=SPEC["seed"], mode=SPEC["cfg"]["mode"])
        # summarize() also calls mean episode length "steps". The UI joins
        # trajectories to the training checkpoint, never to that mean.
        metrics = item["metrics"]
        seeds.append(dict(metrics, mean_episode_steps=metrics["steps"], **key,
                          gates=item["gates"], actor_sha256=item["actor_sha256"]))
        for row in item["rows"]:
            raw.append(dict(row, episode_steps=row["steps"], **key))
    curves = monitor.tail(root / "logs" / KEY / "metrics.jsonl", 5000)
    job = dict(validation_steps=[r["steps"] for r in seeds], attempt=entry["attempt"],
               status=entry["status"], steps=entry["steps"], decision=summary["decision"])
    meta = dict(experiment=EXPERIMENT, state=summary["state"], actual=len(raw),
                expected=len(SPEC["cfg"]["network"]["checkpoints"]) * len(DEV), jobs={KEY: job})
    html = page(dict(meta=meta, raw=raw, seeds=seeds, curves=curves, summary=summary))
    html = html.replace("位置通道对安全成功率的影响", "机体系极坐标短 GAE/rollout · 末段触边用百分数，其他率用比例")
    files = {"report.html": html.encode(), "dev.json": monitor.encode(history).encode(),
             "effective.json": monitor.encode(SPEC).encode(),
             "summary.json": monitor.encode(summary).encode(),
             "gates.json": monitor.encode(summary["gates"]).encode(),
             "curves.csv": csv_bytes(curves, ("job", "attempt", "steps", "reward", "loss", "win", "full"))}
    if raw:
        files["Y_raw.csv"] = csv_bytes(raw, [k for k in raw[0] if k != "path_m"])
        files["seed.csv"] = csv_bytes(seeds, list(seeds[0]))
    for name in ("plan.md", "config.yaml", "freeze.txt"):
        files[name] = (PLAN / name).read_bytes()
    out = root / "reports" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "V2.2-E16_polar_short_gae.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            (out / name).write_bytes(data)
            archive.writestr(name, data)
    with ZipFile(bundle) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise IOError("E16 report archive failed verification")
    return out / "report.html", bundle


def train(root, *, authorized, cloud, resume):
    if not (authorized and cloud):
        raise PermissionError("E16 requires --authorized --cloud")
    queue.require_cloud_linux()
    queue.check_cloud_cuda(torch)
    jobs, digest = plan()
    with queue.exclusive():
        if budget_reached(root):
            raise RuntimeError("E16 CU limit reached")
        if resume:
            if _status(root, digest)["state"] == "finished":
                raise ValueError("E16 already finished")
            path = root / "checkpoints" / KEY / "resume.pt"
            replay_checkpoint.read_file(path, jobs[KEY].identity())
        elif (root / "logs/status.json").exists() or (root / "checkpoints").exists():
            raise FileExistsError("E16 refuses to overwrite an existing queue")
        maps = _Maps(MapRegistry())
        for seed in DEV:
            maps.load(seed, "dev")
        verify_dev(maps.manifest[s].combined for s in DEV)
        torch.set_num_threads(1)
        tb, writer = monitor.tensorboard(root)
        with monitor.live(root, 8765) as web:
            if web != "http://127.0.0.1:8765/":
                raise RuntimeError("E16 monitor port 8765 unavailable")
            # E13's Observer only adds CU and HTTP checks. Same frozen CU cap.
            queue.dispatch(root, jobs, digest, resume=resume, expand=False, quick=False,
                           writer_cls=writer, urls=dict(web=web, tensorboard=tb),
                           experiment=EXPERIMENT, observer_cls=e13.PolarObserver)
        summary = save_summary(root)
        print(monitor.encode(summary), flush=True)
        if summary["state"] != "finished":
            raise SystemExit(3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=EXPERIMENT, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    launch = subs.add_parser("train", allow_abbrev=False)
    for flag in ("authorized", "cloud", "resume"):
        launch.add_argument("--" + flag, action="store_true")
    report = subs.add_parser("report", allow_abbrev=False)
    report.add_argument("--quick", action="store_true", help="仅从已提交的开发评估生成离线报告")
    for sub in (launch, report, subs.add_parser("stop")):
        sub.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.action == "report":
        print(*quick_report(args.out), sep="\n")
    elif args.action == "stop":
        _status(args.out, plan()[1])
        queue.request_stop(args.out)
    else:
        train(args.out, authorized=args.authorized, cloud=args.cloud, resume=args.resume)


if __name__ == "__main__":
    main()
