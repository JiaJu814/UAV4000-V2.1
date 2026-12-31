"""V2.2-E21. Hybrid boundary-unlock polar PPO: H3 (interior vel-anchored + wall/zero unlock) + 87-dim obs."""
import argparse
import copy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from . import e12, e13, e16, e19, e20, monitor, queue, replay_checkpoint
from .batch import FlightBatch, Transition, stack_frames
from .config import FogConfig, WORLD
from .evaluate import _evaluate
from .maps import MapRegistry, require_open
from .metrics import summarize
from .networks import Actor
from .runner import Job

EXPERIMENT = "V2.2-E21"
KEY = "e21-polar-h3-42"
ROOT = queue.HOME / "E21"
PLAN = queue.PROJECT / "experiments/V2.2/E21_polar_h3_boundary"
BASE = "87f57c39eb18b61d5d8f65cbde3231f6e7608da8"
FREEZE = "84081bc375557c3138140087154e7121c246da0c02c0e1b15696d0406f1a3dd2"
DEV = e16.DEV
OBS_DIM_87 = e20.OBS_DIM_87


def frozen_config(folder=PLAN):
    """Verify frozen E21 spec and exact single-factor delta from E16."""
    raw = (folder / "freeze.txt").read_bytes()
    if sha256(raw).hexdigest() != FREEZE:
        raise ValueError("E21 freeze.txt mismatch")
    _, base, plan_line, cfg_line = raw.decode().splitlines()

    def checked(name, line):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != line.split()[0]:
            raise ValueError(f"E21 freeze mismatch: {name}")
        return data

    checked("plan.md", plan_line)
    spec = json.loads(checked("config.yaml", cfg_line))
    parent = (PLAN / spec["inherit_cfg"]).resolve()
    if (base != BASE or not base.startswith(spec["base"])
            or parent != e16.PLAN / "config.yaml"
            or sha256(parent.read_bytes()).hexdigest() != spec["inherit_sha256"]):
        raise ValueError("E21 base or E16 source mismatch")

    expected = e16.frozen_config()
    expected.update(
        experiment=EXPERIMENT,
        base=BASE[:7],
        action_space="polar_body_frame_h3",
        decoder="E12_M0",
        heading_rule="H3_boundary_unlock",
        heading_obs="cos_sin_h_append_85_87",
        inherit_cfg=spec["inherit_cfg"],
        inherit_sha256=spec["inherit_sha256"],
    )
    expected["cfg"]["world"]["obs_dim"] = OBS_DIM_87
    expected["cfg"]["network"]["mlp_projection"] = [OBS_DIM_87, 128]

    def check(fields, source):
        for key, value in fields.items():
            if key not in source:
                raise ValueError(f"unknown E21 field: {key}")
            if isinstance(value, dict):
                check(value, source[key])
            elif value != source[key]:
                raise ValueError(f"E21 configuration drift: {key}")

    check(spec, expected)
    return expected


SPEC = frozen_config()
GATES = SPEC["gates"]


def make_config():
    cfg = e16.make_config()
    object.__setattr__(cfg, "world", replace(cfg.world, obs_dim=OBS_DIM_87))
    object.__setattr__(cfg, "network", replace(cfg.network, mlp_projection=(OBS_DIM_87, 128)))
    if json.loads(cfg.to_json()) != SPEC["cfg"]:
        raise ValueError("E21 effective configuration drift")
    return cfg


def boundary_unlock_heading(heading, action, vel, hit_wall):
    """H3: anchor to physical velocity in interior; unlock via command axis on wall hit or zero speed."""
    vx, vy = float(vel[0]), float(vel[1])
    if bool(hit_wall) or math.hypot(vx, vy) <= e12.EPS:
        return e19.command_heading(heading, action)
    return e12.next_heading(heading, vel)


def h3_dynamics_and_probes():
    """Run E19-equivalent dynamics equivalence, northeast-corner, and north-wall probes for H3."""
    max_err = 0.0
    max_speed = 0.0
    max_acc = 0.0
    steps = 0
    wall_hits = 0
    for name, pos, vel, actions in e12.cases():
        world = (pos.copy(), vel.copy())
        candidate = (pos.copy(), vel.copy())
        h = e12.next_heading(e12.H0, vel)
        for i, action in enumerate(actions):
            desired = e12.world_target(action)
            u, turn = e12.inverse_polar(desired, h)
            target = e12.polar_target((u, turn), h)
            world, hit, ref = e12.motion(*world, action)
            candidate, other, got = e12.motion(*candidate, target / e12.V)
            if hit != other:
                raise ValueError(f"H3 {name} step {i} wall mismatch")
            max_err = max(max_err, float(np.max(np.abs(ref["endpoint_m"] - got["endpoint_m"]))))
            max_speed = max(max_speed, float(np.linalg.norm(got["ramp_mps"], axis=1).max()))
            max_acc = max(max_acc, float(np.linalg.norm(got["accel_mps2"])))
            h = boundary_unlock_heading(h, (u, turn), candidate[1], other)
            wall_hits += int(hit)
            steps += 1

    # 2. Northeast corner probe (4000, 4000), vel=(0,0), h=pi/4, a=(0, -0.1)
    pos = np.array([WORLD.span_m, WORLD.span_m], dtype=float)
    vel = np.array([0.0, 0.0], dtype=float)
    h = math.pi / 4.0
    corner_escape = None
    for st in range(1, 21):
        a = (0.0, -0.1)
        (pos, vel), hit, _ = e12.motion(pos, vel, e12.polar_target(a, h) / e12.V)
        h = boundary_unlock_heading(h, a, vel, hit)
        if pos[0] < WORLD.span_m - 1.0 and pos[1] < WORLD.span_m - 1.0:
            corner_escape = st
            break

    # 3. Single north wall probe (2000, 4000), vel=(10,0), h=pi/6, a=(0, +0.15)
    pos = np.array([2000.0, WORLD.span_m], dtype=float)
    vel = np.array([10.0, 0.0], dtype=float)
    h = math.pi / 6.0
    north_escape = None
    for st in range(1, 21):
        a = (0.0, 0.15)
        (pos, vel), hit, _ = e12.motion(pos, vel, e12.polar_target(a, h) / e12.V)
        h = boundary_unlock_heading(h, a, vel, hit)
        if pos[1] < WORLD.span_m - 1.0:
            north_escape = st
            break

    ok = (steps == 1064 and max_err <= 1e-12 and max_speed <= WORLD.vmax + 1e-9
          and max_acc <= WORLD.accel + 1e-9
          and corner_escape is not None and north_escape is not None)
    return dict(
        ok=ok,
        steps=steps,
        max_endpoint_err_m=max_err,
        max_speed_mps=max_speed,
        max_acc_mps2=max_acc,
        wall_hits=wall_hits,
        corner_escape_step=corner_escape,
        north_wall_escape_step=north_escape,
    )


def e16_single_wall_intent(ckpt_path):
    """Replay frozen E16 160k on dev50 under H0 and measure raw a1 inward/outward intent on single-wall steps."""
    cfg = e16.make_config()
    actor = Actor(cfg, "PPO").cpu().eval().requires_grad_(False)
    blob = replay_checkpoint.read_file(Path(ckpt_path), e16.plan()[0][e16.KEY].identity(), "actor")
    actor.load_state_dict(blob["actor"], strict=True)

    registry = e13._Maps(MapRegistry())
    total_steps = 0
    single_wall = 0
    corner_wall = 0
    inward = 0
    outward = 0
    tangent = 0
    turns = []
    tail_wall_hits = 0
    tail_steps = 0
    covers450 = []

    for seed in DEV:
        env = e13._PolarDev(cfg, split="dev", registry=registry, audit=True)
        frame, _ = env.reset(seed=seed)
        done = False
        while not done:
            px, py = float(env.pos[0]), float(env.pos[1])
            h = float(env.heading)
            with torch.no_grad():
                vec = torch.from_numpy(frame.vec).unsqueeze(0)
                cov = torch.from_numpy(frame.cov40).unsqueeze(0)
                a = actor(vec, cov).squeeze(0).numpy()
            on_w = px <= 1.0
            on_e = px >= WORLD.span_m - 1.0
            on_s = py <= 1.0
            on_n = py >= WORLD.span_m - 1.0
            on_x = on_w or on_e
            on_y = on_s or on_n
            total_steps += 1
            if on_x and on_y:
                corner_wall += 1
            elif on_x or on_y:
                single_wall += 1
                nx = (1.0 if on_w else (-1.0 if on_e else 0.0))
                ny = (1.0 if on_s else (-1.0 if on_n else 0.0))
                turn = math.pi * float(np.clip(a[1], -1.0, 1.0))
                turns.append(abs(turn))
                theta_cmd = h + turn
                dot = math.cos(theta_cmd) * nx + math.sin(theta_cmd) * ny
                if dot > 0.05:
                    inward += 1
                elif dot < -0.05:
                    outward += 1
                else:
                    tangent += 1
            frame, _, term, trunc, _ = env.step(a)
            done = bool(term or trunc)
        m = env.marks()
        covers450.append(m["cover450"])
        tail_wall_hits += m["tail_hits"]
        tail_steps += m["tail_steps"]

    sw = max(1, single_wall)
    return dict(
        ckpt=str(Path(ckpt_path).name),
        dev_maps=len(DEV),
        e16_h0_cover450=float(np.mean(covers450)),
        e16_h0_tail_wall_pct=100.0 * tail_wall_hits / max(1, tail_steps),
        total_steps=total_steps,
        single_wall_steps=single_wall,
        corner_steps=corner_wall,
        single_wall_cmd_inward_pct=100.0 * inward / sw,
        single_wall_cmd_outward_pct=100.0 * outward / sw,
        single_wall_cmd_tangent_pct=100.0 * tangent / sw,
        single_wall_abs_turn_median_rad=float(np.median(turns)) if turns else 0.0,
        single_wall_abs_turn_p90_rad=float(np.quantile(turns, 0.9)) if turns else 0.0,
    )


class BoundaryUnlockBatch(FlightBatch):
    def __init__(self, cfg, seed, lanes):
        super().__init__(cfg, seed, lanes)
        self.registry = e13._Maps(self.registry)
        self.heading = np.full(lanes, e12.H0, dtype=float)
        self.frame = e20.augment_stacked(self.frame, self.heading)

    def step(self, actions):
        if actions.shape != (len(self.envs), 2) or not torch.isfinite(actions).all():
            raise ValueError("expected finite raw polar action pair per lane")
        raw = actions.numpy()
        frames, rewards, dones, truncs, rows = [], [], [], [], []
        for lane, (env, a) in enumerate(zip(self.envs, raw)):
            world = e13.world_action(a, self.heading[lane])
            frame, reward, term, trunc, info = env.step(world)
            self.heading[lane] = boundary_unlock_heading(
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
            raise FloatingPointError("nonfinite E21 reward")
        return Transition(e20.augment_stacked(stack_frames(frames), self.heading),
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
                aug = e20.augment_frame(frame, e12.H0)
                for target, source in zip(self.frame, aug):
                    target[lane].copy_(torch.from_numpy(source))
        return loss, t.episodes

    def snapshot(self):
        return dict(super().snapshot(), heading=self.heading.copy())

    def restore(self, state):
        heading = np.asarray(state.get("heading"), dtype=float)
        if (heading.shape != self.heading.shape or not np.isfinite(heading).all()
                or not (np.abs(heading) <= math.pi + 1e-12).all()):
            raise ValueError("invalid E21 heading snapshot")
        super().restore(state)
        for h, env in zip(heading, self.envs):
            if env.steps == 0 and not math.isclose(h, e12.H0, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("nonzero heading on step-0 restored lane")
        self.heading[:] = heading
        self.frame = e20.augment_stacked(self.frame, self.heading)


class _BoundaryUnlockDev(e13._PolarDev):
    def reset(self, *, seed):
        frame, info = super().reset(seed=seed)
        return e20.augment_frame(frame, self.heading), info

    def step(self, action):
        frame, reward, term, trunc, info = e13.FogEnv.step(
            self, e13.world_action(action, self.heading))
        self.heading = boundary_unlock_heading(
            self.heading, action, self.vel, info["hit_wall"])
        self.walls.append(int(info["hit_wall"]))
        if self.steps <= GATES["step"]:
            self.cells450 = info["covered_cells"]
            self.found450 = info["found_nodes"]
        return e20.augment_frame(frame, self.heading), reward, term, trunc, info


def validate_h3_polar(actor, dev_ids=DEV, *, registry=None, steps=0, trace=True):
    seeds = [require_open(s, "dev") for s in dev_ids]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct dev maps")
    if not isinstance(registry, e13._Maps):
        registry = e13._Maps(registry if registry is not None else MapRegistry())
    with replay_checkpoint.isolated_rng():
        model = copy.deepcopy(actor).cpu().eval().requires_grad_(False)
        envs = [_BoundaryUnlockDev(model.encoder.cfg, split="dev", registry=registry, audit=True)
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
class E21Job(Job):
    cfg: FogConfig = field(default_factory=make_config)

    def __post_init__(self):
        super().__post_init__()
        if (json.loads(self.cfg.to_json()) != SPEC["cfg"] or self.quick or self.smoke
                or self.diagnostics or (self.algo, self.seed, self.lanes, self.device) !=
                (SPEC["algorithm"], SPEC["seed"], SPEC["lanes"], SPEC["device"])):
            raise ValueError("only the frozen E21 pilot is allowed")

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
        return (BoundaryUnlockBatch(self.cfg, self.seed, self.lanes),
                e20.PPO87(self.cfg, self.seed, self.device, self.lanes))

    def evaluate(self, learner, flights, steps):
        return validate_h3_polar(learner.actor, registry=flights.registry, steps=steps)


def plan():
    if frozen_config() != SPEC:
        raise ValueError("E21 specification changed")
    job = E21Job()
    return {KEY: job}, sha256(monitor.encode(job.identity()).encode()).hexdigest()


def _status(root, digest):
    state = monitor.read(root / "logs/status.json", {})
    if (state.get("experiment") != EXPERIMENT or state.get("digest") != digest
            or list(state.get("jobs", {})) != [KEY]):
        raise ValueError("missing or incompatible E21 queue")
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
            raise ValueError("E21 invalid trace or gate inputs")
    metrics = summarize(rows)
    gates = e13.aggregate_gates(rows, metrics)
    if metrics != item["metrics"] or gates != item["gates"]:
        raise ValueError("E21 metric mismatch")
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
        raise ValueError("inconsistent E21 evaluation history")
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
    html = html.replace("位置通道对安全成功率的影响", "机体系极坐标混合航向解锁 (87维+H3) · 末段触边用百分数")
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
    bundle = out / "V2.2-E21_polar_h3_boundary.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            (out / name).write_bytes(data)
            archive.writestr(name, data)
    with ZipFile(bundle) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise IOError("E21 report archive failed verification")
    return out / "report.html", bundle


def train(root, *, authorized, cloud, resume):
    if not (authorized and cloud):
        raise PermissionError("E21 requires --authorized --cloud")
    queue.require_cloud_linux()
    queue.check_cloud_cuda(torch)
    jobs, digest = plan()
    with queue.exclusive():
        if e13.budget_reached(root):
            raise RuntimeError("E21 CU limit reached")
        if resume:
            if _status(root, digest)["state"] == "finished":
                raise ValueError("E21 already finished")
            path = root / "checkpoints" / KEY / "resume.pt"
            replay_checkpoint.read_file(path, jobs[KEY].identity())
        elif (root / "logs/status.json").exists() or (root / "checkpoints").exists():
            raise FileExistsError("E21 refuses to overwrite an existing queue")
        maps = e13._Maps(MapRegistry())
        for seed in DEV:
            maps.load(seed, "dev")
        e16.verify_dev(maps.manifest[s].combined for s in DEV)
        torch.set_num_threads(1)
        tb, writer = monitor.tensorboard(root)
        with monitor.live(root, 8765) as web:
            if web != "http://127.0.0.1:8765/":
                raise RuntimeError("E21 monitor port 8765 unavailable")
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
    pre = subs.add_parser("precheck", allow_abbrev=False)
    pre.add_argument("--e16-ckpt", type=Path, required=True)
    pre.add_argument("--out-json", type=Path, default=None)
    launch = subs.add_parser("train", allow_abbrev=False)
    for flag in ("authorized", "cloud", "resume"):
        launch.add_argument("--" + flag, action="store_true")
    report = subs.add_parser("report", allow_abbrev=False)
    report.add_argument("--quick", action="store_true")
    for sub in (launch, report, subs.add_parser("stop")):
        sub.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.action == "precheck":
        res = dict(
            h3_probes=h3_dynamics_and_probes(),
            e16_wall_intent=e16_single_wall_intent(args.e16_ckpt),
        )
        text = json.dumps(res, indent=2, sort_keys=True)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text + "\n")
        print(text, flush=True)
        if not res["h3_probes"]["ok"]:
            raise SystemExit(2)
    elif args.action == "report":
        print(*quick_report(args.out), sep="\n")
    elif args.action == "stop":
        _status(args.out, plan()[1])
        queue.request_stop(args.out)
    else:
        train(args.out, authorized=args.authorized, cloud=args.cloud, resume=args.resume)


if __name__ == "__main__":
    main()
