"""Frozen E13 CPU replay. Alternative targets never enter the flight dynamics."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import e12, e13, replay_checkpoint
from .evaluate import _evaluate
from .maps import MapRegistry
from .networks import Actor, weight_hash

PLAN = e13.PLAN.parent / "E14_e13_diag"
BASE = "2ac9fa0958fdd98038303901f4a4467694263bf7"
FREEZE = "59b6e379fb7afb2b18f25b96c8db2cd1cda0fae9a904f2f6a4b9f1509a6cd699"
PENDING = "<!-- E14 --> A–E 待云端 CPU 复算，数值 NA。"
SPAN = e13.WORLD.span_m


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"E14 freeze mismatch: {path.name}")
    return data


def frozen_config(folder=PLAN):
    _, base, plan, config = checked(folder / "freeze.txt", FREEZE).decode().splitlines()
    checked(folder / "plan.md", plan.split()[0])
    spec = json.loads(checked(folder / "config.yaml", config.split()[0]))
    if (base != BASE or not base.startswith(spec["base"]) or spec["id"] != "V2.2-E14"
            or list(e13.DEV) != list(range(spec["dev"][0], spec["dev"][1] + 1))
            or spec["tail"] != e13.GATES["tail"] or spec["zero_mps"] != e12.EPS
            or (e12.H0, e12.V, SPAN) != (0, 20, 4000)):
        raise ValueError("E14 protocol drift")
    return spec


P = frozen_config()

# From the exact E13 summary identified in config.yaml. Its results/ is gitignored.
JOB_SHA = "901213a4d97bb29b3db6e6120319a33c8107ed9ea842ec57e366585dfea9b904"
ARCHIVE = {
    40000: ("6a9e01901ae5a71592655131af48c8ca0e723dc16b3791648e26759c01fa0fa0", 90.23333333333333),
    80000: ("c2d7f1df6c8716235948638b6e6e7d8a58c6e1cdfc6c0f047d2513a2a0442deb", 96.38333333333334),
    160000: ("11989bb46005114d7af9d3a43a96674306b5ffaf94d9ba07c9462a4b1dd7e512", 92.15),
}


def inputs():
    jobs, digest = e13.plan()
    job = jobs[e13.KEY]
    if (digest != JOB_SHA or list(ARCHIVE) != P["steps"]
            or job.seed != P["seed"] or list(job.validation_steps) != P["steps"]
            or not isinstance(job, e13.E13Job)):
        raise ValueError("E13 identity or checkpoint list mismatch")
    source = e13.PLAN / "results/summary.json"
    if source.exists():
        ref = json.loads(checked(source, P["e13_summary_sha256"]))
        archived = {r["steps"]: (r["actor_sha256"], r["gates"]["tail_wall_pct"])
                    for r in ref["evaluations"]}
        if archived != ARCHIVE or ref["digest"] != digest:
            raise ValueError("E13 archived actors mismatch")
    records = [dict(steps=s, actor_sha256=h, tail_wall_pct=t) for s, (h, t) in ARCHIVE.items()]
    return job, records


def load_actor(folder, job, record):
    step = record["steps"]
    path = folder / f"{step}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing E13 checkpoint: {path.name}")
    packet = replay_checkpoint.read_file(path, job.identity(), "actor")
    expected = record["actor_sha256"]
    if packet["steps"] != step or packet["actor_sha256"] != expected:
        raise ValueError(f"{step}: wrong step or actor_sha256")
    model = Actor(job.cfg, job.algo).cpu().eval().requires_grad_(False)
    model.load_state_dict(packet["actor"], strict=True)
    if weight_hash(model) != expected or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError(f"{step}: invalid actor weights")
    return model, packet["map_hashes"]


# SI units. Unprefixed flight state is post-step, heading_pre drives the decoder.
TRACE = np.dtype([
    ("step", "i4"), ("a0", "f8"), ("a1", "f8"), ("speed_mps", "f8"), ("turn_rad", "f8"),
    ("heading_pre", "f8"), ("x_pre", "f8"), ("y_pre", "f8"), ("vx_pre", "f8"), ("vy_pre", "f8"),
    ("heading", "f8"), ("x", "f8"), ("y", "f8"), ("vx", "f8"), ("vy", "f8"),
    ("hit_wall", "?"), ("found_nodes", "i4"), ("covered_cells", "i4"), ("pinned", "?"),
])


class TraceDev(e13._PolarDev):
    def reset(self, *, seed):
        self.log = []
        return super().reset(seed=seed)

    def step(self, action):
        a0, a1 = map(float, action)
        if not (-1 <= a0 <= 1 and -1 <= a1 <= 1):
            raise ValueError("invalid deterministic action")
        before = (self.heading, *self.pos, *self.vel)
        transition = super().step(action)
        info = transition[-1]
        if not all(map(math.isfinite, (*self.pos, *self.vel, self.heading, transition[1]))):
            raise FloatingPointError(f"nonfinite flight on dev {self.map_seed}")
        self.log.append((self.steps, a0, a1, e12.V*(1+a0)/2, math.pi*a1, *before,
                         self.heading, *self.pos, *self.vel, info["hit_wall"],
                         info["found_nodes"], info["covered_cells"], False))
        return transition

    def trace(self):
        data = np.array(self.log, dtype=TRACE)
        tail = data[-P["tail"]:]
        tail["pinned"] = tail["hit_wall"]
        return data


def rollout(model, hashes, seeds=e13.DEV):
    # Keep E13's batch order and inactive lanes for identical actor inputs.
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in e13.DEV for s in seeds):
        raise ValueError("distinct dev50 maps only")
    maps = e13._Maps(MapRegistry())
    envs = [TraceDev(model.encoder.cfg, split="dev", registry=maps, audit=True) for _ in seeds]
    frames = [env.reset(seed=s)[0] for env, s in zip(envs, seeds)]
    if len(seeds) == len(e13.DEV):
        e13.verify_dev(maps.manifest[s].combined for s in seeds)
    for s in seeds:
        if tuple(hashes[s]) != tuple(maps.manifest[s]):
            raise ValueError(f"checkpoint map mismatch: {s}")
    result = _evaluate(model, envs, frames, maps.manifest, "normal")
    logs = []
    for s, env, row in zip(seeds, envs, result["rows"]):
        data = env.trace()
        row.update(env.marks())
        if (s != row["map_seed"] or not env.done or len(data) != row["steps"]
                or data["hit_wall"].sum() != row["walls"] or data["pinned"].sum() != row["tail_hits"]):
            raise ValueError(f"incomplete trace: {s}")
        logs.append(data)
    if len(logs) != len(seeds) or result["actor_sha256"] != weight_hash(model):
        raise ValueError("incomplete batch or actor changed")
    return result, logs


def first(mask):
    return int(mask.argmax()) + 1 if mask.any() else None


def boundary(data):
    x, y = data["x"], data["y"]
    ex, ey = (x == 0) | (x == SPAN), (y == 0) | (y == SPAN)
    edge = ex | ey
    dwell = edge[:-1] & edge[1:]
    return dict(end_edge=bool(edge[-1]), end_corner=bool(ex[-1] and ey[-1]),
                first_edge=first(edge), first_hit=first(data["hit_wall"]),
                first_return=first(edge & np.maximum.accumulate(~edge)),
                left_edge=bool((edge[:-1] & ~edge[1:]).any()) if edge.any() else None,
                dwell=bool(dwell.any()),
                left_after_dwell=bool((dwell[:-1] & ~edge[2:]).any()) if dwell.any() else None)


def mean(values):
    return float(values.mean()) if values.size else None


def describe(out, key, values):
    out[key + "_mean"] = mean(values)
    q = np.quantile(values, P["quantiles"]) if values.size else [None]*3
    for suffix, value in zip(("_p05", "_p50", "_p95"), q):
        out[key + suffix] = float(value) if value is not None else None


def actions(out, data, prefix=""):
    for field in ("a0", "a1", "speed_mps"):
        describe(out, prefix + field, data[field])
    describe(out, prefix + "abs_turn_rad", abs(data["turn_rad"]))
    out[prefix + "fast_rate"] = mean(data["speed_mps"] >= P["fast_mps"])
    out[prefix + "slow_rate"] = mean(data["speed_mps"] <= P["slow_mps"])
    out[prefix + "turn_sat_rate"] = mean(abs(data["a1"]) >= P["abs_a1"])
    out[prefix + "near_raw_rate"] = mean(np.hypot(data["a0"], data["a1"]) <= P["near_raw_l2"])


def heading_stats(out, data):
    # Use the same scalar hypot and atan2 as E12 at the threshold and angle seam.
    speed = np.array([math.hypot(x, y) for x, y in zip(data["vx"], data["vy"])])
    rest = speed <= P["zero_mps"]
    pre_rest = np.array([math.hypot(x, y) <= P["zero_mps"]
                         for x, y in zip(data["vx_pre"], data["vy_pre"])])
    turning = abs(data["turn_rad"]) > P["turn_eps_rad"]
    held = rest & (data["heading"] == data["heading_pre"])
    if not np.array_equal(rest, held):
        raise ValueError("E13 heading hold failed")
    out.update(zero_steps=int(rest.sum()), zero_rate=mean(rest), heading_hold_steps=int(held.sum()),
               zero_turn_rate=mean(turning[rest]), pre_zero_steps=int(pre_rest.sum()),
               pre_zero_turn_rate=mean(turning[pre_rest]))
    moving = data[~rest]
    angles = np.array([math.atan2(y, x) for x, y in zip(moving["vx"], moving["vy"])])
    for name in ("heading", "heading_pre"):
        diff = abs((moving[name] - angles + math.pi) % (2*math.pi) - math.pi)
        describe(out, name + "_velocity_rad", diff)


def counterfactual(out, data):
    x, y = data["x_pre"], data["y_pre"]
    distance = np.column_stack((x, SPAN-x, y, SPAN-y))
    nearest = distance.min(axis=1)
    normals = distance == nearest[:, None]
    raw = np.column_stack((data["a0"], data["a1"]))
    # E12 handles cardinal directions exactly. Unit rays also exist at a0=-1.
    ray = np.array([e12.polar_target((1., a1), h) for a1, h in
                    zip(data["a1"], data["heading_pre"])]) / e12.V
    targets = dict(polar=ray * data["speed_mps"][:, None], world=e12.world_target(raw),
                   abs=ray * (e12.V * abs(raw[:, :1])),
                   relu=ray * (e12.V * np.maximum(raw[:, :1], 0.)))
    groups = dict(interior=nearest > 0, boundary=nearest == 0, pinned=data["pinned"])
    for group, mask in groups.items():
        out[group + "_steps"] = int(mask.sum())
    for name in P["decoders"]:
        vx, vy = targets[name].T
        speed = np.hypot(vx, vy)
        outward = ((np.column_stack((-vx, vx, -vy, vy)) > 0) & normals).any(axis=1)
        if name == "world":
            out["world_slow_rate"] = mean(speed <= P["world_slow_mps"])
        for group, mask in groups.items():
            key = group + "_" + name
            out[key + "_out_rate"] = mean(outward[mask])
            out[key + "_mps_mean"] = mean(speed[mask])
            if name == "world":
                out[key + "_slow_rate"] = mean(speed[mask] <= P["world_slow_mps"])
    out["pinned_polar_minus_world"] = (out["pinned_polar_out_rate"] - out["pinned_world_out_rate"]
                                       if out["pinned_steps"] else None)


def summarize(record, result, logs):
    step = record["steps"]
    maps = []
    for row, trace in zip(result["rows"], logs):
        maps.append(dict(checkpoint=step, map_seed=row["map_seed"], combined=row["map_hashes"]["combined"],
                         steps=len(trace), walls=int(row["walls"]), tail_hits=row["tail_hits"],
                         tail_steps=row["tail_steps"], tail_wall_pct=row["tail_wall_pct"],
                         end_x=float(trace["x"][-1]), end_y=float(trace["y"][-1]),
                         found_nodes=int(row["found_nodes"]), covered_cells=int(row["covered_cells"]),
                         reason=row["reason"], **boundary(trace)))
    data = np.concatenate(logs)
    walls = np.array([m["walls"] for m in maps])
    tail = math.fsum(m["tail_wall_pct"] for m in maps) / len(maps)
    out = dict(checkpoint=step, actor_sha256=result["actor_sha256"], maps=len(maps),
               steps=len(data), wall_rate=mean(data["hit_wall"]), tail_wall_pct=tail,
               e13_tail_wall_pct=record["tail_wall_pct"],
               walls_mean=mean(walls), walls_max=int(walls.max()),
               all_tail_hit_maps=sum(m["tail_hits"] == P["tail"] for m in maps))
    for key in ("end_edge", "end_corner", "left_edge", "dwell", "left_after_dwell"):
        out[key + "_maps"] = sum(m[key] is True for m in maps)
    for key in ("first_edge", "first_hit", "first_return"):
        steps = np.array([m[key] for m in maps if m[key] is not None])
        out[key + "_maps"] = len(steps)
        describe(out, key, steps)
    actions(out, data)
    actions(out, data[data["pinned"]], "pinned_")
    heading_stats(out, data)
    counterfactual(out, data)
    return out, maps


def measured(rows):
    def fmt(x):
        return "NA" if x is None else f"{x:.5g}"

    lines = ["同一 seed 42 的 dev50 确定性回放。除末段触边为百分数外，率均为比例。"
             "速度单位 m/s，角度单位 rad。表中三列依次为 40k、80k、160k。",
             "", "|指标|40k|80k|160k|", "|---|---:|---:|---:|"]
    fields = {
        "a0 均值": "a0_mean", "a1 均值": "a1_mean", "目标速度中位数": "speed_mps_p50",
        "近零动作率": "near_raw_rate", "步末零速率": "zero_rate",
        "保持航向步数": "heading_hold_steps", "步前零速时转向率": "pre_zero_turn_rate",
        "碰壁率": "wall_rate", "末段触边 %": "tail_wall_pct",
        "E13 归档末段触边 %": "e13_tail_wall_pct",
        "贴边终点图数": "end_edge_maps", "角点终点图数": "end_corner_maps",
        "连续贴边后离开图数": "left_after_dwell_maps", "pinned 步数": "pinned_steps",
        "pinned a0 均值": "pinned_a0_mean", "pinned a1 均值": "pinned_a1_mean",
        "世界系速度≤0.2 比例": "world_slow_rate",
    }
    for name in P["decoders"]:
        fields[f"pinned {name} 外向率"] = f"pinned_{name}_out_rate"
    fields["pinned 极坐标与世界系外向率之差"] = "pinned_polar_minus_world"
    for title, key in fields.items():
        lines.append("|" + title + "|" + "|".join(fmt(r[key]) for r in rows) + "|")
    lines.extend(["", "abs 和 relu 沿用 E12 方向，速度分别为 20·abs(a0) 和 20·max(a0,0)。"
                  "pinned 按末段实际碰壁步取样。只比较指令，无法据此判断替换解码后的轨迹或因果。",
                  "", "summary.json 与 metrics.csv 按检查点列全量指标。maps.csv 逐图记录，"
                  "steps.csv.gz 按检查点、图号、步号记录。_pre 为步前，其余状态为步末。"
                  "first_edge、first_hit、first_return 分别为首次贴边、碰壁、从内部返边。"
                  "空组记 null 或留空。训练、恢复和训练监控不适用。"])
    return "\n".join(lines)


def write_rows(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnose(folder, dest):
    job, records = inputs()
    # Validate all three numeric snapshots before starting any flights.
    models = [load_actor(folder, job, r) for r in records]
    rows, maps = [], []
    with gzip.open(dest / "steps.csv.gz", "wt", encoding="utf8", newline="", compresslevel=5) as stream:
        writer = csv.writer(stream)
        writer.writerow(("checkpoint", "map_seed", *TRACE.names))
        for record, (model, hashes) in zip(records, models):
            result, logs = rollout(model, hashes)
            metrics, flights = summarize(record, result, logs)
            if metrics["actor_sha256"] != record["actor_sha256"]:
                raise ValueError("E13 replay actor changed")
            rows.append(metrics)
            maps.extend(flights)
            for flight, trace in zip(flights, logs):
                writer.writerows((record["steps"], flight["map_seed"], *t) for t in trace.tolist())
    summary = dict(experiment=P["id"], base=BASE, freeze_sha256=FREEZE, config=P,
                   e13_job_sha256=JOB_SHA,
                   python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                   device="cpu", threads=torch.get_num_threads(), dev_sha256=e13.SPEC["dev_sha256"],
                   episodes=len(maps), training_steps=0, evaluations=rows)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                       encoding="utf8")
    write_rows(dest / "metrics.csv", rows)
    write_rows(dest / "maps.csv", maps)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=P["id"], allow_abbrev=False)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PLAN / "results")
    args = parser.parse_args(argv)
    out = args.out.absolute()
    report = PLAN / "report.md"
    template = report.read_text(encoding="utf8")
    if template.count(PENDING) != 1:
        raise ValueError("expected one pending E14 report marker")
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError("expected new or empty results directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=out.parent) as tmp, replay_checkpoint.isolated_rng():
        staging = Path(tmp) / "results"
        staging.mkdir()
        rows = diagnose(args.ckpt_dir, staging)
        if ([r["checkpoint"] for r in rows] != P["steps"]
                or any(r["maps"] != len(e13.DEV) for r in rows)):
            raise ValueError("expected three complete dev50 replays")
        filled = template.replace(PENDING, measured(rows))
        if report.read_text(encoding="utf8") != template:
            raise ValueError("E14 report changed during replay")
        # A custom output directory may be on another filesystem.
        with TemporaryDirectory(dir=PLAN) as scratch:
            draft = Path(scratch) / "report.md"
            draft.write_text(filled, encoding="utf8")
            staging.rename(out)
            draft.replace(report)
    for r in rows:
        print(f"{r['checkpoint']} dev{r['maps']} tail={r['tail_wall_pct']:.2f}% "
              f"edge={r['end_edge_maps']} corner={r['end_corner_maps']} pinned={r['pinned_steps']}")


if __name__ == "__main__":
    main()
