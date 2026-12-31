"""V2.2-E20. Markov polar PPO: 87-dim obs (+cos/sin h) + H2 command-axis heading."""
import argparse
import copy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import e12, e13, e16, e19, monitor, queue, replay_checkpoint
from .batch import FlightBatch, Transition, stack_frames
from .config import FogConfig, WORLD
from .evaluate import _evaluate
from .learners import PPO
from .maps import MapRegistry, require_open
from .metrics import summarize
from .networks import Actor, Critic, Encoder, channel_input, weight_hash
from .observation import Frame
from .runner import Job

EXPERIMENT = "V2.2-E20"
KEY = "e20-polar-markov-42"
ROOT = queue.HOME / "E20"
PLAN = queue.PROJECT / "experiments/V2.2/E20_polar_markov"
BASE = "d2c30372654162e758d819ee8ad51752920b806f"
FREEZE = "d9eae241787cb58c2dd7a27249d8d2ee8947b51755e269c24df4323f3f3a933f"
DEV = e16.DEV
OBS_DIM_87 = 87


def frozen_config(folder=PLAN):
    """Verify frozen E20 spec and exact single-factor delta from E16."""
    raw = (folder / "freeze.txt").read_bytes()
    if sha256(raw).hexdigest() != FREEZE:
        raise ValueError("E20 freeze.txt mismatch")
    _, base, plan_line, cfg_line = raw.decode().splitlines()

    def checked(name, line):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != line.split()[0]:
            raise ValueError(f"E20 freeze mismatch: {name}")
        return data

    checked("plan.md", plan_line)
    spec = json.loads(checked("config.yaml", cfg_line))
    parent = (PLAN / spec["inherit_cfg"]).resolve()
    if (base != BASE or not base.startswith(spec["base"])
            or parent != e16.PLAN / "config.yaml"
            or sha256(parent.read_bytes()).hexdigest() != spec["inherit_sha256"]):
        raise ValueError("E20 base or E16 source mismatch")

    expected = e16.frozen_config()
    expected.update(
        experiment=EXPERIMENT,
        base=BASE[:7],
        action_space="polar_body_frame_h2",
        decoder="E12_M0",
        heading_rule="H2_command_axis",
        heading_obs="cos_sin_h_append_85_87",
        inherit_cfg=spec["inherit_cfg"],
        inherit_sha256=spec["inherit_sha256"],
    )
    expected["cfg"]["world"]["obs_dim"] = OBS_DIM_87
    expected["cfg"]["network"]["mlp_projection"] = [OBS_DIM_87, 128]

    def check(fields, source):
        for key, value in fields.items():
            if key not in source:
                raise ValueError(f"unknown E20 field: {key}")
            if isinstance(value, dict):
                check(value, source[key])
            elif value != source[key]:
                raise ValueError(f"E20 configuration drift: {key}")

    check(spec, expected)
    return expected


SPEC = frozen_config()
GATES = SPEC["gates"]


def make_config():
    cfg = e16.make_config()
    object.__setattr__(cfg, "world", replace(cfg.world, obs_dim=OBS_DIM_87))
    object.__setattr__(cfg, "network", replace(cfg.network, mlp_projection=(OBS_DIM_87, 128)))
    if json.loads(cfg.to_json()) != SPEC["cfg"]:
        raise ValueError("E20 effective configuration drift")
    return cfg


def mlp_input_87(vec):
    if vec.shape[-1] != OBS_DIM_87:
        raise ValueError("expected 87 columns")
    out = vec.clone()
    out[..., 4:64] *= 1.0 / math.sqrt(WORLD.n)
    return out


def augment_frame(frame, heading):
    h = float(heading)
    if not math.isfinite(h):
        raise ValueError("nonfinite heading")
    extra = np.array([math.cos(h), math.sin(h)], dtype=np.float32)
    return Frame(np.concatenate((frame.vec, extra)), frame.cov40)


def augment_stacked(stacked, headings):
    vecs, covs = stacked
    arr = vecs.numpy()
    hs = np.asarray(headings, dtype=np.float64)
    extra = np.column_stack((np.cos(hs), np.sin(hs))).astype(np.float32)
    return torch.from_numpy(np.concatenate((arr, extra), axis=-1)), covs


class Encoder87(Encoder):
    """Same seed-42 initialization on base 85 dims + CNN; zero-pad (0, 2) for (cos h, sin h)."""
    def __init__(self, cfg, with_action=False):
        super().__init__(cfg, with_action=with_action)
        if cfg.world.obs_dim != OBS_DIM_87:
            raise ValueError("Encoder87 requires obs_dim=87")
        layer = self.mlp[0]
        layer.weight = nn.Parameter(F.pad(layer.weight.detach(), (0, 2)))
        layer.in_features = OBS_DIM_87

    def forward(self, vec, cov, action=None, intervention="normal"):
        shape = vec.shape[:-1]
        if vec.shape[-1] != OBS_DIM_87 or cov.shape != (*shape, 40, 40):
            raise ValueError("mismatched 87-dim vector and coverage axes")
        flat = vec.reshape(-1, OBS_DIM_87)
        image = channel_input(flat, cov.reshape(-1, 40, 40), self.cfg, intervention)
        features = [self.mlp(mlp_input_87(flat)), self.cnn(image)]
        if self.with_action:
            if action is None or action.shape != (*shape, 2):
                raise ValueError("Q requires an action for each frame")
            features.append(action.reshape(-1, 2))
        return self.fusion(torch.cat(features, -1)).reshape(*shape, 256)


class Actor87(Actor):
    def __init__(self, cfg, algo):
        nn.Module.__init__(self)
        if algo != "PPO":
            raise ValueError("E20 supports PPO only")
        self.encoder = Encoder87(cfg)
        self.mean = nn.Linear(256, 2)
        self.algo = algo
        self.log_std = nn.Parameter(torch.full((2,), cfg.network.ppo_log_std))


class Critic87(Critic):
    def __init__(self, cfg, *, q=False):
        nn.Module.__init__(self)
        self.encoder = Encoder87(cfg, with_action=q)
        self.head = nn.Linear(256, 1)


class PPO87(PPO):
    def __init__(self, cfg, seed, device="cpu", lanes=16):
        self.device = torch.device(device)
        self.lanes = lanes
        self.cfg = cfg.network.schedule
        if self.cfg.rollout_size % lanes:
            raise ValueError("unaligned rollout")
        self.updates = 0
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.actor = Actor87(cfg, self.algo).to(device)
        self.critic = Critic87(cfg).to(device)
        self.params = list(chain(self.actor.parameters(), self.critic.parameters()))
        self.opt = torch.optim.Adam(self.params, lr=self.cfg.ppo_lr)
        self.pending = []


class MarkovPolarBatch(FlightBatch):
    def __init__(self, cfg, seed, lanes):
        super().__init__(cfg, seed, lanes)
        self.registry = e13._Maps(self.registry)
        self.heading = np.full(lanes, e12.H0, dtype=float)
        self.frame = augment_stacked(self.frame, self.heading)

    def step(self, actions):
        if actions.shape != (len(self.envs), 2) or not torch.isfinite(actions).all():
            raise ValueError("expected finite raw polar action pair per lane")
        raw = actions.numpy()
        world = np.stack([e13.world_action(a, h) for a, h in zip(raw, self.heading)])
        t = super().step(torch.from_numpy(world))
        for i, a in enumerate(raw):
            self.heading[i] = e19.command_heading(self.heading[i], a)
        if not torch.isfinite(t.reward).all():
            raise FloatingPointError("nonfinite E20 reward")
        return Transition(augment_stacked(t.next_frame, self.heading),
                          t.reward, t.done, t.truncated, t.episodes)

    def tick(self, learner, steps):
        actions, aux = learner.act(self.frame, steps)
        t = self.step(actions)
        loss = learner.observe(self.frame, actions, aux, t._replace(episodes=[]), steps)
        self.frame = t.next_frame
        if t.episodes:
            self.frame = tuple(x.clone() for x in t.next_frame)
            for lane, seed in self.pool.assign(row["lane"] for row in t.episodes).items():
                self.heading[lane] = e12.H0
                frame, _ = self.envs[lane].reset(seed=seed)
                aug = augment_frame(frame, e12.H0)
                for target, source in zip(self.frame, aug):
                    target[lane].copy_(torch.from_numpy(source))
        return loss, t.episodes

    def snapshot(self):
        return dict(super().snapshot(), heading=self.heading.copy())

    def restore(self, state):
        heading = np.asarray(state.get("heading"), dtype=float)
        if (heading.shape != self.heading.shape or not np.isfinite(heading).all()
                or not (np.abs(heading) <= math.pi + 1e-12).all()):
            raise ValueError("invalid E20 heading snapshot")
        super().restore(state)
        for h, env in zip(heading, self.envs):
            if env.steps == 0 and not math.isclose(h, e12.H0, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("nonzero heading on step-0 restored lane")
        self.heading[:] = heading
        self.frame = augment_stacked(self.frame, self.heading)


class _MarkovPolarDev(e13._PolarDev):
    def reset(self, *, seed):
        frame, info = super().reset(seed=seed)
        return augment_frame(frame, self.heading), info

    def step(self, action):
        frame, reward, term, trunc, info = e13.FogEnv.step(
            self, e13.world_action(action, self.heading))
        self.heading = e19.command_heading(self.heading, action)
        self.walls.append(int(info["hit_wall"]))
        if self.steps <= GATES["step"]:
            self.cells450 = info["covered_cells"]
            self.found450 = info["found_nodes"]
        return augment_frame(frame, self.heading), reward, term, trunc, info


def validate_markov_polar(actor, dev_ids=DEV, *, registry=None, steps=0, trace=True):
    seeds = [require_open(s, "dev") for s in dev_ids]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct dev maps")
    if not isinstance(registry, e13._Maps):
        registry = e13._Maps(registry if registry is not None else MapRegistry())
    with replay_checkpoint.isolated_rng():
        model = copy.deepcopy(actor).cpu().eval().requires_grad_(False)
        envs = [_MarkovPolarDev(model.encoder.cfg, split="dev", registry=registry, audit=True)
                for _ in seeds]
        frames = [env.reset(seed=s)[0] for env, s in zip(envs, seeds)]
        if len(seeds) == len(DEV):
            e16.verify_dev(registry.manifest[s].combined for s in DEV)
        result = _evaluate(model, envs, frames, registry.manifest, "normal", trace=trace)
    for row, env in zip(result["rows"], envs):
        row.update(env.marks())
    result.update(steps=steps, gates=e13.aggregate_gates(result["rows"], result["metrics"]))
    return result


@dataclass(frozen=True)
class E20Job(Job):
    cfg: FogConfig = field(default_factory=make_config)

    def __post_init__(self):
        super().__post_init__()
        if (json.loads(self.cfg.to_json()) != SPEC["cfg"] or self.quick or self.smoke
                or self.diagnostics or (self.algo, self.seed, self.lanes, self.device) !=
                (SPEC["algorithm"], SPEC["seed"], SPEC["lanes"], SPEC["device"])):
            raise ValueError("only the frozen E20 pilot is allowed")

    @property
    def save_motion(self):
        return True

    def identity(self):
        return dict(super().identity(), experiment=EXPERIMENT, base=BASE,
                    action_space=SPEC["action_space"], decoder=SPEC["decoder"],
                    heading_rule=SPEC["heading_rule"], heading_obs=SPEC["heading_obs"],
                    gates=copy.deepcopy(GATES), freeze_sha256=FREEZE,
                    dev_sha256=SPEC["dev_sha256"], max_cu=SPEC["max_cu"])

    def components(self):
        return (MarkovPolarBatch(self.cfg, self.seed, self.lanes),
                PPO87(self.cfg, self.seed, self.device, self.lanes))

    def evaluate(self, learner, flights, steps):
        return validate_markov_polar(learner.actor, registry=flights.registry, steps=steps)


def plan():
    if frozen_config() != SPEC:
        raise ValueError("E20 specification changed")
    job = E20Job()
    return {KEY: job}, sha256(monitor.encode(job.identity()).encode()).hexdigest()


def _status(root, digest):
    state = monitor.read(root / "logs/status.json", {})
    if (state.get("experiment") != EXPERIMENT or state.get("digest") != digest
            or list(state.get("jobs", {})) != [KEY]):
        raise ValueError("missing or incompatible E20 queue")
    return state


def _verified_record(item):
    rows = item["rows"]
    if [r["map_seed"] for r in rows] != list(DEV):
        raise ValueError("expected ordered dev50")
    e16.verify_dev(r["map_hashes"]["combined"] for r in rows)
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
            raise ValueError("E20 invalid trace or gate inputs")
    metrics = summarize(rows)
    gates = e13.aggregate_gates(rows, metrics)
    if metrics != item["metrics"] or gates != item["gates"]:
        raise ValueError("E20 metric mismatch")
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
        raise ValueError("inconsistent E20 evaluation history")
    records = [_verified_record(item) for item in history]
    final = records[-1]["gates"] if finished else None
    summary = dict(experiment=EXPERIMENT, job=KEY, digest=digest, state=state["state"],
                   steps=entry["steps"], best_step=entry.get("best_step"), evaluations=records,
                   gates=final, decision=e13.decision(final) if final else None)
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
    html = html.replace("位置通道对安全成功率的影响", "机体系极坐标马尔可夫闭环 (87维+H2) · 末段触边用百分数")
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
    bundle = out / "V2.2-E20_polar_markov.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            (out / name).write_bytes(data)
            archive.writestr(name, data)
    with ZipFile(bundle) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise IOError("E20 report archive failed verification")
    return out / "report.html", bundle


def train(root, *, authorized, cloud, resume):
    if not (authorized and cloud):
        raise PermissionError("E20 requires --authorized --cloud")
    queue.require_cloud_linux()
    queue.check_cloud_cuda(torch)
    jobs, digest = plan()
    with queue.exclusive():
        if e13.budget_reached(root):
            raise RuntimeError("E20 CU limit reached")
        if resume:
            if _status(root, digest)["state"] == "finished":
                raise ValueError("E20 already finished")
            path = root / "checkpoints" / KEY / "resume.pt"
            replay_checkpoint.read_file(path, jobs[KEY].identity())
        elif (root / "logs/status.json").exists() or (root / "checkpoints").exists():
            raise FileExistsError("E20 refuses to overwrite an existing queue")
        maps = e13._Maps(MapRegistry())
        for seed in DEV:
            maps.load(seed, "dev")
        e16.verify_dev(maps.manifest[s].combined for s in DEV)
        torch.set_num_threads(1)
        tb, writer = monitor.tensorboard(root)
        with monitor.live(root, 8765) as web:
            if web != "http://127.0.0.1:8765/":
                raise RuntimeError("E20 monitor port 8765 unavailable")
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
