"""V2.2-E24. Reward rebalance + 16-dim ego-frame public exploration/wall features (101-dim) + H3."""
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

from . import e12, e13, e16, e21, e23, monitor, queue, replay_checkpoint
from .batch import FlightBatch, Transition, stack_frames
from .config import FogConfig, WORLD
from .evaluate import _evaluate
from .learners import PPO
from .maps import MapRegistry, require_open
from .metrics import summarize
from .networks import Actor, Critic, Encoder, channel_input
from .observation import Frame
from .runner import Job

EXPERIMENT = "V2.2-E24"
KEY = "e24-ego-frontier-42"
ROOT = queue.HOME / "E24"
PLAN = queue.PROJECT / "experiments/V2.2/E24_ego_frontier_obs"
BASE = "55df9d68ff623b470dd4fd16c704a9987884d155"
FREEZE = "4b6fa5170647fa1bb3262fcb41cd449faa7454b516746b08b1aa60e873ea61e4"
DEV = e16.DEV
OBS_DIM_101 = 101
EXTRA_DIM = 16

# Precomputed 40x40 grid cell centers (meters)
_AXIS = 50.0 + 100.0 * np.arange(40, dtype=np.float64)
_GX, _GY = np.meshgrid(_AXIS, _AXIS)  # shape (40, 40)


def frozen_config(folder=PLAN):
    """Verify frozen E24 spec and exact delta from E23."""
    raw = (folder / "freeze.txt").read_bytes()
    if sha256(raw).hexdigest() != FREEZE:
        raise ValueError("E24 freeze.txt mismatch")
    _, base, plan_line, cfg_line = raw.decode().splitlines()

    def checked(name, line):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != line.split()[0]:
            raise ValueError(f"E24 freeze mismatch: {name}")
        return data

    checked("plan.md", plan_line)
    spec = json.loads(checked("config.yaml", cfg_line))
    parent = (PLAN / spec["inherit_cfg"]).resolve()
    if (base != BASE or not base.startswith(spec["base"])
            or parent != e23.PLAN / "config.yaml"
            or sha256(parent.read_bytes()).hexdigest() != spec["inherit_sha256"]):
        raise ValueError("E24 base or E23 source mismatch")

    expected = e23.frozen_config()
    expected.update(
        experiment=EXPERIMENT,
        base=BASE[:7],
        action_space="polar_body_frame_h3",
        decoder="E12_M0",
        heading_rule="H3_boundary_unlock",
        heading_obs="ego_16d_append_85_101",
        inherit_cfg=spec["inherit_cfg"],
        inherit_sha256=spec["inherit_sha256"],
    )
    expected["cfg"]["world"]["obs_dim"] = OBS_DIM_101
    expected["cfg"]["network"]["mlp_projection"] = [OBS_DIM_101, 128]

    def check(fields, source):
        for key, value in fields.items():
            if key not in source:
                raise ValueError(f"unknown E24 field: {key}")
            if isinstance(value, dict):
                check(value, source[key])
            elif value != source[key]:
                raise ValueError(f"E24 configuration drift: {key}")

    check(spec, expected)
    return expected


SPEC = frozen_config()
GATES = SPEC["gates"]


def make_config():
    cfg = e23.make_config()
    object.__setattr__(cfg, "world", replace(cfg.world, obs_dim=OBS_DIM_101))
    object.__setattr__(cfg, "network", replace(cfg.network, mlp_projection=(OBS_DIM_101, 128)))
    if json.loads(cfg.to_json()) != SPEC["cfg"]:
        raise ValueError("E24 effective configuration drift")
    return cfg


def _ray_dist(x, y, dx, dy):
    """Exact ray distance from (x, y) in [0, span]^2 along unit vector (dx, dy) to box boundary."""
    span = float(WORLD.span_m)
    t = math.inf
    if dx > 1e-12:
        t = min(t, (span - x) / dx)
    elif dx < -1e-12:
        t = min(t, -x / dx)
    if dy > 1e-12:
        t = min(t, (span - y) / dy)
    elif dy < -1e-12:
        t = min(t, -y / dy)
    return max(0.0, min(span, t)) / span


def ego_features(pos, cov40, heading):
    """Compute 16-dim strictly public ego-frame features from (pos, cov40, heading)."""
    x, y = float(pos[0]), float(pos[1])
    h = float(heading)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(h)):
        raise ValueError("nonfinite pose for ego_features")
    c, s = math.cos(h), math.sin(h)

    # 4 ego-frame ray distances to walls: front(h), left(h+pi/2), back(h+pi), right(h-pi/2)
    d_front = _ray_dist(x, y, c, s)
    d_left = _ray_dist(x, y, -s, c)
    d_back = _ray_dist(x, y, -c, -s)
    d_right = _ray_dist(x, y, s, -c)

    # 8 ego-frame unexplored sector densities + 2D ego-frame unexplored centroid unit vector
    unexp = np.clip(1.0 - np.asarray(cov40, dtype=np.float64) / 100.0, 0.0, 1.0)
    dx = _GX - x
    dy = _GY - y
    rx = dx * c + dy * s
    ry = -dx * s + dy * c
    dist = np.hypot(rx, ry)
    w = 1.0 / (dist + 400.0)
    wu = w * unexp

    bins = (np.floor(np.arctan2(ry, rx) * (4.0 / math.pi) + 0.5).astype(np.int64) & 7).ravel()
    num = np.bincount(bins, weights=wu.ravel(), minlength=8)
    den = np.bincount(bins, weights=w.ravel(), minlength=8)
    sectors = num / np.maximum(den, 1e-9)

    inv_d = 1.0 / (dist + 1.0)
    ux = float(np.sum(wu * rx * inv_d))
    uy = float(np.sum(wu * ry * inv_d))
    unorm = math.hypot(ux, uy)
    if unorm > 1e-9:
        ux /= unorm
        uy /= unorm
    else:
        ux = uy = 0.0

    out = np.empty(EXTRA_DIM, dtype=np.float32)
    out[0] = c
    out[1] = s
    out[2] = d_front
    out[3] = d_left
    out[4] = d_back
    out[5] = d_right
    out[6:14] = sectors
    out[14] = ux
    out[15] = uy
    return out


def augment_frame_101(frame, pos, heading):
    extra = ego_features(pos, frame.cov40, heading)
    return Frame(np.concatenate((frame.vec, extra)), frame.cov40)


def augment_stacked_101(stacked, envs, headings):
    vecs, covs = stacked
    arr = vecs.numpy()
    cov_arr = covs.numpy()
    extras = np.stack([ego_features(env.pos, cov_arr[i], headings[i])
                       for i, env in enumerate(envs)])
    return torch.from_numpy(np.concatenate((arr, extras), axis=-1)), covs


def mlp_input_101(vec):
    if vec.shape[-1] != OBS_DIM_101:
        raise ValueError("expected 101 columns")
    out = vec.clone()
    out[..., 4:64] *= 1.0 / math.sqrt(WORLD.n)
    return out


class Encoder101(Encoder):
    """Same seed-42 init on base 85 dims + CNN; zero-pad (0, 16) for ego features."""
    def __init__(self, cfg, with_action=False):
        super().__init__(cfg, with_action=with_action)
        if cfg.world.obs_dim != OBS_DIM_101:
            raise ValueError("Encoder101 requires obs_dim=101")
        layer = self.mlp[0]
        layer.weight = nn.Parameter(F.pad(layer.weight.detach(), (0, EXTRA_DIM)))
        layer.in_features = OBS_DIM_101

    def forward(self, vec, cov, action=None, intervention="normal"):
        shape = vec.shape[:-1]
        if vec.shape[-1] != OBS_DIM_101 or cov.shape != (*shape, 40, 40):
            raise ValueError("mismatched 101-dim vector and coverage axes")
        flat = vec.reshape(-1, OBS_DIM_101)
        image = channel_input(flat, cov.reshape(-1, 40, 40), self.cfg, intervention)
        features = [self.mlp(mlp_input_101(flat)), self.cnn(image)]
        if self.with_action:
            if action is None or action.shape != (*shape, 2):
                raise ValueError("Q requires an action for each frame")
            features.append(action.reshape(-1, 2))
        return self.fusion(torch.cat(features, -1)).reshape(*shape, 256)


class Actor101(Actor):
    def __init__(self, cfg, algo):
        nn.Module.__init__(self)
        if algo != "PPO":
            raise ValueError("E24 supports PPO only")
        self.encoder = Encoder101(cfg)
        self.mean = nn.Linear(256, 2)
        self.algo = algo
        self.log_std = nn.Parameter(torch.full((2,), cfg.network.ppo_log_std))


class Critic101(Critic):
    def __init__(self, cfg, *, q=False):
        nn.Module.__init__(self)
        self.encoder = Encoder101(cfg, with_action=q)
        self.head = nn.Linear(256, 1)


class PPO101(PPO):
    def __init__(self, cfg, seed, device="cpu", lanes=16):
        self.device = torch.device(device)
        self.lanes = lanes
        self.cfg = cfg.network.schedule
        if self.cfg.rollout_size % lanes:
            raise ValueError("unaligned rollout")
        self.updates = 0
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.actor = Actor101(cfg, self.algo).to(device)
        self.critic = Critic101(cfg).to(device)
        self.params = list(chain(self.actor.parameters(), self.critic.parameters()))
        self.opt = torch.optim.Adam(self.params, lr=self.cfg.ppo_lr)
        self.pending = []


class EgoFrontierBatch(FlightBatch):
    def __init__(self, cfg, seed, lanes):
        super().__init__(cfg, seed, lanes)
        self.registry = e13._Maps(self.registry)
        self.heading = np.full(lanes, e12.H0, dtype=float)
        self.frame = augment_stacked_101(self.frame, self.envs, self.heading)

    def step(self, actions):
        if actions.shape != (len(self.envs), 2) or not torch.isfinite(actions).all():
            raise ValueError("expected finite raw polar action pair per lane")
        raw = actions.numpy()
        frames, rewards, dones, truncs, rows = [], [], [], [], []
        for lane, (env, a) in enumerate(zip(self.envs, raw)):
            world = e13.world_action(a, self.heading[lane])
            frame, reward, term, trunc, info = env.step(world)
            self.heading[lane] = e21.boundary_unlock_heading(
                self.heading[lane], a, env.vel, info["hit_wall"])
            frames.append(frame)
            rewards.append(reward)
            dones.append(bool(term or trunc))
            truncs.append(bool(trunc))
            if dones[-1]:
                rows.append(dict(env.stats.finish(info), lane=lane,
                                 map_hashes=env.registry.manifest[env.map_seed]._asdict()))
        rew = torch.tensor(rewards, dtype=torch.float32)
        if not torch.isfinite(rew).all():
            raise FloatingPointError("nonfinite E24 reward")
        return Transition(augment_stacked_101(stack_frames(frames), self.envs, self.heading),
                          rew, torch.tensor(dones), torch.tensor(truncs), rows)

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
                aug = augment_frame_101(frame, self.envs[lane].pos, e12.H0)
                for target, source in zip(self.frame, aug):
                    target[lane].copy_(torch.from_numpy(source))
        return loss, t.episodes

    def snapshot(self):
        return dict(super().snapshot(), heading=self.heading.copy())

    def restore(self, state):
        heading = np.asarray(state.get("heading"), dtype=float)
        if (heading.shape != self.heading.shape or not np.isfinite(heading).all()
                or not (np.abs(heading) <= math.pi + 1e-12).all()):
            raise ValueError("invalid E24 heading snapshot")
        super().restore(state)
        for h, env in zip(heading, self.envs):
            if env.steps == 0 and not math.isclose(h, e12.H0, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("nonzero heading on step-0 restored lane")
        self.heading[:] = heading
        self.frame = augment_stacked_101(self.frame, self.envs, self.heading)


class _EgoFrontierDev(e13._PolarDev):
    def reset(self, *, seed):
        frame, info = super().reset(seed=seed)
        return augment_frame_101(frame, self.pos, self.heading), info

    def step(self, action):
        frame, reward, term, trunc, info = e13.FogEnv.step(
            self, e13.world_action(action, self.heading))
        self.heading = e21.boundary_unlock_heading(
            self.heading, action, self.vel, info["hit_wall"])
        self.walls.append(int(info["hit_wall"]))
        if self.steps <= GATES["step"]:
            self.cells450 = info["covered_cells"]
            self.found450 = info["found_nodes"]
        return augment_frame_101(frame, self.pos, self.heading), reward, term, trunc, info


def validate_ego_frontier(actor, dev_ids=DEV, *, registry=None, steps=0, trace=True):
    seeds = [require_open(s, "dev") for s in dev_ids]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct dev maps")
    if not isinstance(registry, e13._Maps):
        registry = e13._Maps(registry if registry is not None else MapRegistry())
    with replay_checkpoint.isolated_rng():
        model = copy.deepcopy(actor).cpu().eval().requires_grad_(False)
        envs = [_EgoFrontierDev(model.encoder.cfg, split="dev", registry=registry, audit=True)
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
class E24Job(Job):
    cfg: FogConfig = field(default_factory=make_config)

    def __post_init__(self):
        super().__post_init__()
        if (json.loads(self.cfg.to_json()) != SPEC["cfg"] or self.quick or self.smoke
                or self.diagnostics or (self.algo, self.seed, self.lanes, self.device) !=
                (SPEC["algorithm"], SPEC["seed"], SPEC["lanes"], SPEC["device"])):
            raise ValueError("only the frozen E24 run is allowed")

    @property
    def save_motion(self):
        return True

    def identity(self):
        return dict(super().identity(), experiment=EXPERIMENT, base=BASE,
                    action_space=SPEC["action_space"], decoder=SPEC["decoder"],
                    heading_rule=SPEC["heading_rule"], heading_obs=SPEC["heading_obs"],
                    rewards=copy.deepcopy(SPEC["cfg"]["rewards"]),
                    gates=copy.deepcopy(GATES), freeze_sha256=FREEZE,
                    dev_sha256=SPEC["dev_sha256"], max_cu=SPEC["max_cu"])

    def components(self):
        return (EgoFrontierBatch(self.cfg, self.seed, self.lanes),
                PPO101(self.cfg, self.seed, self.device, self.lanes))

    def evaluate(self, learner, flights, steps):
        return validate_ego_frontier(learner.actor, registry=flights.registry, steps=steps)


def plan():
    if frozen_config() != SPEC:
        raise ValueError("E24 specification changed")
    job = E24Job()
    return {KEY: job}, sha256(monitor.encode(job.identity()).encode()).hexdigest()


def _status(root, digest):
    state = monitor.read(root / "logs/status.json", {})
    if (state.get("experiment") != EXPERIMENT or state.get("digest") != digest
            or list(state.get("jobs", {})) != [KEY]):
        raise ValueError("missing or incompatible E24 queue")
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
            raise ValueError("E24 invalid trace or gate inputs")
    metrics = summarize(rows)
    gates = e13.aggregate_gates(rows, metrics)
    if metrics != item["metrics"] or gates != item["gates"]:
        raise ValueError("E24 metric mismatch")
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
        raise ValueError("inconsistent E24 evaluation history")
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
    html = html.replace("位置通道对安全成功率的影响", "奖励重平衡 + 机体系探索/边界感知 (101维+H3) · 末段触边用百分数")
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
    bundle = out / "V2.2-E24_ego_frontier_obs.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            (out / name).write_bytes(data)
            archive.writestr(name, data)
    with ZipFile(bundle) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise IOError("E24 report archive failed verification")
    return out / "report.html", bundle


def train(root, *, authorized, cloud, resume):
    if not (authorized and cloud):
        raise PermissionError("E24 requires --authorized --cloud")
    queue.require_cloud_linux()
    queue.check_cloud_cuda(torch)
    jobs, digest = plan()
    with queue.exclusive():
        if e13.budget_reached(root):
            raise RuntimeError("E24 CU limit reached")
        if resume:
            if _status(root, digest)["state"] == "finished":
                raise ValueError("E24 already finished")
            path = root / "checkpoints" / KEY / "resume.pt"
            replay_checkpoint.read_file(path, jobs[KEY].identity())
        elif (root / "logs/status.json").exists() or (root / "checkpoints").exists():
            raise FileExistsError("E24 refuses to overwrite an existing queue")
        maps = e13._Maps(MapRegistry())
        for seed in DEV:
            maps.load(seed, "dev")
        e16.verify_dev(maps.manifest[s].combined for s in DEV)
        torch.set_num_threads(1)
        tb, writer = monitor.tensorboard(root)
        with monitor.live(root, 8765) as web:
            if web != "http://127.0.0.1:8765/":
                raise RuntimeError("E24 monitor port 8765 unavailable")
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
