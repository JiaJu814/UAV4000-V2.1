"""V2.2-E22. E16 polar short-GAE extended budget (320k) single-factor control."""
import argparse
import copy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from . import e13, e16, monitor, queue, replay_checkpoint
from .config import FogConfig, WORLD
from .e13 import (DEV, aggregate_gates, budget_reached, decision,
                  validate_polar, verify_dev)
from .learners import PPO
from .maps import MapRegistry
from .metrics import summarize
from .runner import Job

EXPERIMENT = "V2.2-E22"
KEY = "e22-e16-320k-42"
ROOT = queue.HOME / "E22"
PLAN = queue.PROJECT / "experiments/V2.2/E22_e16_320k"
BASE = "87f57c39eb18b61d5d8f65cbde3231f6e7608da8"
FREEZE = "cb07a9cdf3621089feaee42e0e4f774d0c540d699882d5699c9263c12ae64ff9"


def frozen_config(folder=PLAN):
    """Resolve E16 defaults. Only steps, checkpoints, and gates.at change to 320k."""
    raw = (folder / "freeze.txt").read_bytes()
    if sha256(raw).hexdigest() != FREEZE:
        raise ValueError("E22 freeze.txt mismatch")
    _, base, plan_line, config_line = raw.decode().splitlines()

    def checked(name, line):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != line.split()[0]:
            raise ValueError(f"E22 freeze mismatch: {name}")
        return data

    checked("plan.md", plan_line)
    spec = json.loads(checked("config.yaml", config_line))
    parent = (PLAN / spec["inherit_cfg"]).resolve()
    if (base != BASE or not base.startswith(spec["base"])
            or parent != e16.PLAN / "config.yaml"
            or sha256(parent.read_bytes()).hexdigest() != spec["inherit_sha256"]):
        raise ValueError("E22 base or E16 source mismatch")

    expected = e16.frozen_config()
    expected.update(
        experiment=EXPERIMENT,
        base=BASE[:7],
        inherit_cfg=spec["inherit_cfg"],
        inherit_sha256=spec["inherit_sha256"],
    )
    expected["gates"]["at"] = 320000
    expected["cfg"]["network"]["checkpoints"] = [40000, 80000, 160000, 240000, 320000]
    expected["cfg"]["network"]["schedule"]["steps"] = 320000

    def check(fields, source):
        for key, value in fields.items():
            if key not in source:
                raise ValueError(f"unknown E22 field: {key}")
            if isinstance(value, dict):
                check(value, source[key])
            elif value != source[key]:
                raise ValueError(f"E22 configuration drift: {key}")

    check(spec, expected)
    return expected


SPEC = frozen_config()
GATES = SPEC["gates"]


def make_config():
    cfg = e16.make_config()
    schedule = replace(cfg.network.schedule, steps=320000)
    schedule.validate()
    object.__setattr__(cfg, "network", replace(
        cfg.network,
        checkpoints=(40000, 80000, 160000, 240000, 320000),
        schedule=schedule,
    ))
    if json.loads(cfg.to_json()) != SPEC["cfg"]:
        raise ValueError("E22 effective configuration drift")
    return cfg


@dataclass(frozen=True)
class E22Job(Job):
    cfg: FogConfig = field(default_factory=make_config)

    def __post_init__(self):
        super().__post_init__()
        if (json.loads(self.cfg.to_json()) != SPEC["cfg"] or self.quick or self.smoke
                or self.diagnostics or (self.algo, self.seed, self.lanes, self.device) !=
                (SPEC["algorithm"], SPEC["seed"], SPEC["lanes"], SPEC["device"])):
            raise ValueError("only the frozen E22 run is allowed")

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
        raise ValueError("E22 specification changed")
    job = E22Job()
    return {KEY: job}, sha256(monitor.encode(job.identity()).encode()).hexdigest()


def _status(root, digest):
    state = monitor.read(root / "logs/status.json", {})
    if (state.get("experiment") != EXPERIMENT or state.get("digest") != digest
            or list(state.get("jobs", {})) != [KEY]):
        raise ValueError("missing or incompatible E22 queue")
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
            raise ValueError("E22 invalid trace or gate inputs")
    metrics = summarize(rows)
    gates = aggregate_gates(rows, metrics)
    if metrics != item["metrics"] or gates != item["gates"]:
        raise ValueError("E22 metric mismatch")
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
        raise ValueError("inconsistent E22 evaluation history")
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
    from .report import csv_bytes, page

    summary, history, entry = evidence(root)
    save_summary(root, summary)
    raw, seeds = [], []
    for item in history:
        key = dict(job=KEY, steps=item["steps"], seed=SPEC["seed"], mode=SPEC["cfg"]["mode"])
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
    html = html.replace("位置通道对安全成功率的影响", "E16 极坐标短 GAE 320k 延长验证 · 末段触边用百分数")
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
    bundle = out / "V2.2-E22_e16_320k.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            (out / name).write_bytes(data)
            archive.writestr(name, data)
    with ZipFile(bundle) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise IOError("E22 report archive failed verification")
    return out / "report.html", bundle


def _install_e22_checkpoint_save():
    """Allow 240000.pt / 320000.pt inside E22 without modifying frozen replay_checkpoint.py."""
    import hashlib
    import io
    import os
    import zlib
    orig_save = replay_checkpoint.save

    def _save_e22(folder, identity, state, name="resume.pt"):
        if name not in ("240000.pt", "320000.pt"):
            return orig_save(folder, identity, state, name=name)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / name
        tmp = dest.with_suffix(".tmp")
        with io.BytesIO() as buffer:
            torch.save(replay_checkpoint._plain(dict(identity=identity, kind="actor", state=state)), buffer)
            blob = zlib.compress(buffer.getbuffer(), 1)
        with tmp.open("wb") as stream:
            torch.save(dict(schema=replay_checkpoint.SCHEMA,
                            sha256=hashlib.sha256(blob).hexdigest(),
                            zlib=replay_checkpoint._bytes_tensor(blob)), stream)
            stream.flush()
            os.fsync(stream.fileno())
        replay_checkpoint.read_file(tmp, identity, "actor")
        os.replace(tmp, dest)
        return dest

    replay_checkpoint.save = _save_e22


def train(root, *, authorized, cloud, resume):
    if not (authorized and cloud):
        raise PermissionError("E22 requires --authorized --cloud")
    queue.require_cloud_linux()
    queue.check_cloud_cuda(torch)
    _install_e22_checkpoint_save()
    jobs, digest = plan()
    with queue.exclusive():
        if budget_reached(root):
            raise RuntimeError("E22 CU limit reached")
        if resume:
            st = _status(root, digest)
            if st["state"] == "finished":
                raise ValueError("E22 already finished")
            if st["jobs"][KEY]["status"] == "failed":
                st["state"] = "paused"
                st["jobs"][KEY]["status"] = "paused"
                st["jobs"][KEY]["error"] = None
                monitor.atomic(root / "logs/status.json", st)
            path = root / "checkpoints" / KEY / "resume.pt"
            replay_checkpoint.read_file(path, jobs[KEY].identity())
        elif (root / "logs/status.json").exists() or (root / "checkpoints").exists():
            raise FileExistsError("E22 refuses to overwrite an existing queue")
        maps = e13._Maps(MapRegistry())
        for seed in DEV:
            maps.load(seed, "dev")
        verify_dev(maps.manifest[s].combined for s in DEV)
        torch.set_num_threads(1)
        tb, writer = monitor.tensorboard(root)
        with monitor.live(root, 8765) as web:
            if web != "http://127.0.0.1:8765/":
                raise RuntimeError("E22 monitor port 8765 unavailable")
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
    report.add_argument("--quick", action="store_true")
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
