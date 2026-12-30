"""V2.2-E18. Synthetic motion checks, paired priors and fixed E14 commands only."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import e12

PLAN = e12.FOLDER.parent / "E18_zero_center_polar"
BASE = "73359fdd81f9d6ee4e4aa2505de442276e3102af"
FREEZE = "518a0ebae837d16f05cb1a6c4d57eacfd2c3e843b99dc4ea8d1fe5210275bc14"
PENDING = "<!-- E18 --> 待云端 CPU 核验，结果 NA。训练、监控和断点不适用。"


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"E18 SHA-256 mismatch: {path.name}")
    return data


def frozen_config(folder=PLAN):
    _, base, plan, config = checked(folder / "freeze.txt", FREEZE).decode().splitlines()
    checked(folder / "plan.md", plan.split()[0])
    spec = json.loads(checked(folder / "config.yaml", config.split()[0]))
    if base != BASE or not base.startswith(spec["base"]) or spec["id"] != "V2.2-E18":
        raise ValueError("E18 identity drift")
    for key in ("seed", "vmax", "accel", "atol", "span_m", "dt_s", "heading_eps_mps",
                "initial_heading_rad", "reset_dev", "samples", "quantiles", "angle_bins",
                "zero_mps", "saturated_mps"):
        if spec[key] != e12.P[key]:
            raise ValueError(f"E12 parameter drift: {key}")
    return spec


P = frozen_config()
M0, M1, M2 = P["decoders"]
V = e12.V


def decode(arm, action, heading=e12.H0):
    """Return scalar speed and Cartesian command. Support one heading per E14 row."""
    a = e12.clipped(action)
    h = np.asarray(heading, dtype=float)
    if h.shape not in ((), a.shape[:-1]) or not np.isfinite(h).all():
        raise ValueError("invalid heading")
    u = a[..., 0]
    if arm == M0:
        speed = V * (1 + u) / 2
    elif arm == M1:
        speed = V * np.maximum(u, 0.)
    elif arm == M2:
        speed = V * np.abs(u)
    else:
        raise ValueError("unknown decoder")
    # Same cardinal cleanup as E12, including +/- pi. No division by speed.
    theta = h + math.pi * a[..., 1]
    axis = np.remainder(theta, math.pi)
    ray = np.stack((np.where(axis == math.pi/2, 0., np.cos(theta)),
                    np.where(axis == 0., 0., np.sin(theta))), axis=-1)
    return speed, speed[..., None] * ray


def reachability(arm):
    """Check the inverse radius witnesses on both branches, including exact rest."""
    r = np.linspace(0., 1., 1025)
    turns = np.linspace(-1., 1., len(r))
    a = np.column_stack((2*r-1 if arm == M0 else r, turns))
    speed, target = decode(arm, a)
    err = e12.error(speed, V*r, "inverse speed")
    seam = e12.error(decode(arm, (1., -1.))[1], decode(arm, (1., 1.))[1], "pi seam")
    result = dict(range_mps=[float(speed.min()), float(speed.max())],
                  grid_points=len(r), inverse_error_mps=err, seam_error_mps=seam)
    # Starting at rest, turning through pi at or below the hold threshold must
    # never set a new heading. Check the actual terminal velocity, not the command.
    h = math.pi/2
    for radius in (0., e12.EPS/(2*V)):
        u = 2*radius-1 if arm == M0 else radius
        _, tiny = decode(arm, (u, 1.), h)
        (pos, vel), hit, _ = e12.motion(np.ones(2), np.zeros(2), tiny/V)
        e12.require(not hit and e12.next_heading(h, vel) == h, arm + " heading hold")
        if radius == 0.:
            e12.require(not vel.any() and (pos == 1.).all(), arm + " rest drift")
            result["rest_displacement_m"] = float(np.linalg.norm(pos-1.))
        else:
            e12.require(0 < math.hypot(*vel) <= e12.EPS, arm + " tiny speed")
            result["tiny_final_mps"] = math.hypot(*vel)
    if arm != M0:
        neg, opposite = decode(arm, np.column_stack((-r, turns)))
        if arm == M1:
            e12.require(not neg.any() and not opposite.any(), "M1 rest interval")
            result["stop_interval"] = [-1, 0]
        else:
            result["branch_error_mps"] = e12.error(target, opposite, "M2 +/- ambiguity")
            result["nonzero_speed_preimages"] = 2
    return result


def dynamics():
    """Match world targets, not raw actions. Only synthetic cases enter trajectory()."""
    results = {}
    for arm in P["decoders"]:
        maxima = {}
        steps = walls = 0
        peak_v = peak_a = 0.
        for name, pos, vel, actions in e12.cases():
            world = candidate = (pos, vel)
            h = e12.next_heading(e12.H0, vel)
            for i, action in enumerate(actions):
                desired = e12.world_target(action)
                radial, turn = e12.inverse_polar(desired, h)
                u = radial if arm == M0 else math.hypot(*desired)/V
                if arm == M2 and i % 2:
                    u = -u
                e12.require(max(abs(u), abs(turn)) <= 1 + e12.TOL, "inverse domain")
                _, target = decode(arm, (u, turn), h)
                label = f"{arm} {name} step {i}"
                err = e12.error(target, desired, label)
                maxima["command_mps"] = max(maxima.get("command_mps", 0.), err)
                # motion calls production trajectory and checks the free ramp,
                # clipped path, terminal velocity, speed and acceleration limits.
                world, hit, ref = e12.motion(*world, action)
                candidate, other, got = e12.motion(*candidate, target/V)
                e12.require(hit == other, label + " wall mismatch")
                if i == 0 and name.startswith(("edge", "corner")):
                    e12.require(hit, label + " missing wall")
                    e12.error(candidate[0], pos, "clipped position")
                    e12.error(candidate[1], 0., "outward velocity")
                for key, value in ref.items():
                    e12.require(np.shape(value) == np.shape(got[key]), label + " grid")
                    diff = e12.error(value, got[key], label + " " + key)
                    maxima[key] = max(maxima.get(key, 0.), diff)
                peak_v = max(peak_v, float(np.linalg.norm(got["ramp_mps"], axis=1).max()))
                peak_a = max(peak_a, float(np.linalg.norm(got["accel_mps2"])))
                h = e12.next_heading(h, candidate[1])
                walls += int(hit)
                steps += 1
        results[arm] = dict(reachability=reachability(arm), steps=steps, walls=walls,
                            max_abs=maxima, peak_mps=peak_v, peak_mps2=peak_a)
    return results


def paired(values, **group):
    """One row per decoder. Differences are in physical units or rate fractions."""
    baseline = values[M0]
    for arm, metrics in values.items():
        delta = {"delta_" + k: None if v is None or baseline[k] is None else v - baseline[k]
                 for k, v in metrics.items()}
        yield dict(group, decoder=arm, **metrics, **delta)


def priors():
    evidence, raw = e12.policy_checks()
    rng = np.random.default_rng(P["seed"])
    shape = (P["samples"], 2)
    batches = dict(uniform=rng.uniform(-1., 1., shape), ppo_clip=raw.clamp(-1., 1.).numpy())
    e12.require(list(batches) == P["priors"], "prior groups")
    rows = []
    for prior, a in batches.items():
        e12.require(a.shape == shape, "prior sample count")
        values = {}
        for arm in P["decoders"]:
            _, target = decode(arm, a)
            if arm == M0:
                e12.error(target, e12.polar_target(a), "E12 baseline")
            stats = e12.distribution(target)
            lo, mid, hi = stats["q_mps"]
            values[arm] = dict(speed_mps_p05=lo, speed_mps_p50=mid, speed_mps_p95=hi,
                               zero_rate=stats["zero"], saturated_rate=stats["saturated"],
                               angle_tv=stats["angle_tv"])
        rows.extend(paired(values, prior=prior, samples=len(a)))
    return evidence, rows


FIELDS = ("checkpoint", "map_seed", "step", "a0", "a1", "heading_pre", "x_pre", "y_pre",
          "hit_wall", "pinned", "found_nodes")


def read_steps(path):
    # Parse the very same compressed bytes that passed the identity check.
    blob = checked(path, P["steps_sha256"])
    flags = {"True": True, "False": False}
    with gzip.open(io.BytesIO(blob), "rt", encoding="utf8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(set(header)) != len(header) or not set(FIELDS).issubset(header):
            raise ValueError("invalid E14 columns")
        indices = [header.index(k) for k in FIELDS]
        lo, hi = P["dev"]
        count = P["steps_per_map"]
        for cp, expected in zip(P["checkpoints"], P["pinned_steps"]):
            data = np.empty(((hi-lo+1)*count, 5))
            pinned = np.empty(len(data), dtype=bool)
            for i in range(len(data)):
                row = next(reader, [])
                if len(row) != len(header):
                    raise ValueError("truncated E14 row")
                checkpoint, seed, step, *numbers, wall, pin, found = (row[j] for j in indices)
                if (int(checkpoint), int(seed), int(step)) != (cp, lo+i//count, i%count+1):
                    raise ValueError("incomplete or unordered E14 dev steps")
                if (pin not in flags or wall not in flags or (flags[pin] and not flags[wall])
                        or not 0 <= int(found) <= e12.WORLD.n):
                    raise ValueError("invalid E14 step metadata")
                data[i] = numbers
                pinned[i] = flags[pin]
            if (not np.isfinite(data).all() or (abs(data[:, :2]) > 1).any()
                    or (abs(data[:, 2]) > math.pi).any() or (data[:, 3:] < 0).any()
                    or (data[:, 3:] > P["span_m"]).any() or pinned.sum() != expected):
                raise ValueError(f"invalid E14 values or pinned count at {cp}")
            yield cp, data, pinned
        if next(reader, None) is not None:
            raise ValueError("extra E14 steps")


def command_stats(speed, outward):
    if not speed.size:
        return dict.fromkeys(("speed_mps_mean", "speed_mps_p50", "speed_mps_p95",
                              "zero_rate", "slow_rate", "out_rate"))
    mid, hi = np.quantile(speed, [.5, .95])
    return dict(speed_mps_mean=float(speed.mean()), speed_mps_p50=float(mid),
                speed_mps_p95=float(hi), zero_rate=float((speed <= P["replay_zero_mps"]).mean()),
                slow_rate=float((speed <= P["slow_mps"]).mean()), out_rate=float(outward.mean()))


def replay(path):
    rows = []
    for cp, data, pinned in read_steps(path):
        x, y = data[:, 3:].T
        distances = np.column_stack((x, P["span_m"]-x, y, P["span_m"]-y))
        nearest = distances == distances.min(axis=1, keepdims=True)
        values = {}
        for arm in P["decoders"]:
            speed, target = decode(arm, data[:, :2], data[:, 2])
            vx, vy = target.T
            outward = ((np.column_stack((-vx, vx, -vy, vy)) > 0) & nearest).any(axis=1)
            stats = command_stats(speed, outward)
            subset = command_stats(speed[pinned], outward[pinned])
            stats.update({"pinned_" + k: v for k, v in subset.items()})
            values[arm] = stats
        rows.extend(paired(values, checkpoint=cp, maps=len(data)//P["steps_per_map"],
                           steps=len(data), pinned_steps=int(pinned.sum())))
    return rows


def measured(summary):
    def fmt(value):
        return "NA" if value is None else f"{value:.5g}"

    def table(rows, group, titles, fields):
        lines.extend(["", f"|{group}|解码|{titles}|", "|---|---|" + "---:|"*len(fields)])
        for row in rows:
            cells = [fmt(row[k]) for k in fields]
            lines.append(f"|{row[group]}|{row['decoder']}|" + "|".join(cells) + "|")

    lines = ["## A 同目标运动核验", "",
             "闭圆盘内任意目标取 r=速度/20，转角取相对航向主值除以 π。"
             "M0 取 2r−1，M1 取 r，M2 取 ±r。三者均可达 0–20 m/s。"
             "M1 的非正半轴给出精确零指令。M2 对正速度有两个原像，并非双射。"
             "静止时方向任意，±π 同向。", ""]
    for arm, d in summary["dynamics"].items():
        lines.append(f"- {arm} 合成 {d['steps']} 步，触边 {d['walls']} 步，"
                     f"端点最大误差 {d['max_abs']['endpoint_m']:.3g} m，"
                     f"峰值 {d['peak_mps']:.5g} m/s、{d['peak_mps2']:.5g} m/s²。")
    lines.extend(["", "## B 配对先验", "",
                  "速度单位 m/s，率为比例，Δ 为同组减 M0。先验零速≤1e−8，饱和≥19.99999999，"
                  "角度 TV 仅用运动样本。"])
    table(summary["priors"], "prior", "P05|P50|P95|ΔP50|零速|Δ零速|饱和|TV",
          ("speed_mps_p05", "speed_mps_p50", "speed_mps_p95", "delta_speed_mps_p50",
           "zero_rate", "delta_zero_rate", "saturated_rate", "angle_tv"))
    lines.extend(["", "## C E14 固定指令回放", "",
                  "零速≤0.01，慢速≤0.2。p 表示原 pinned 步，外向率分母含停止指令。"
                  "Δp均速≥0 即为反例。"])
    table(summary["metrics"], "checkpoint", "均速|P50|P95|外向|p步|p均速|Δp均速|p零速|p外向|Δp外向",
          ("speed_mps_mean", "speed_mps_p50", "speed_mps_p95", "out_rate", "pinned_steps",
           "pinned_speed_mps_mean", "delta_pinned_speed_mps_mean", "pinned_zero_rate",
           "pinned_out_rate", "delta_pinned_out_rate"))
    lines.extend(["", "## D 结论与限制", ""])
    for arm in (M1, M2):
        rows = [r for r in summary["metrics"] if r["decoder"] == arm]
        diffs = [r["delta_pinned_speed_mps_mean"] for r in rows]
        valid = [v for v in diffs if v is not None]
        lines.append(f"- {arm} 在 {len(valid)} 个可评检查点中有 {sum(v < 0 for v in valid)} 个"
                     f"降低了 pinned 指令均速，另有 {len(rows)-len(valid)} 个缺测。")
    lines.extend(["", "正速度下方向不变。外向率下降可能仅因指令归零，零速指令也不保证立即停下。"
                  "这里只比较先验和原状态上的指令，未推进替换轨迹，不能断言重训后脱墙或搜索改善。"
                  "建议先比较两种映射在全部步和 pinned 步的慢速率，检查减速是否也影响搜索阶段，"
                  "再决定是否另立单因素试验。", "",
                  "完整统计与差值见 results/priors.csv、metrics.csv。核验误差、配置和输入摘要见 "
                  "results/summary.json。空组记 NA。零训练、零新图、零新回合，训练监控和恢复不适用。"])
    return "\n".join(lines)


def diagnose(steps):
    metrics = replay(steps)
    motion = dynamics()
    policy, prior_rows = priors()
    e12.require(len(metrics) == 9 and len(prior_rows) == 6, "incomplete E18 tables")
    return dict(experiment=P["id"], base=BASE, freeze_sha256=FREEZE, config=P,
                steps_sha256=P["steps_sha256"], python=platform.python_version(),
                numpy=np.__version__, torch=torch.__version__, device="cpu",
                threads=torch.get_num_threads(), training_steps=0, new_maps=0, rollouts=0,
                dynamics=motion, heading=e12.heading_checks(), policy=policy,
                priors=prior_rows, metrics=metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=P["id"], allow_abbrev=False)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PLAN / "results")
    args = parser.parse_args(argv)
    report = PLAN / "report.md"
    template = report.read_text(encoding="utf8")
    if report.is_symlink() or template.count(PENDING) != 1:
        raise ValueError("expected one pending E18 report marker")
    out = args.out.absolute()
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError("expected new or empty results directory")
    torch.set_num_threads(P["threads"])
    summary = diagnose(args.steps)
    encoded = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    filled = template.replace(PENDING, measured(summary))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp, TemporaryDirectory(dir=PLAN) as scratch:
        staging = Path(tmp) / "results"
        staging.mkdir()
        (staging / "summary.json").write_text(encoded, encoding="utf8")
        for key in ("metrics", "priors"):
            rows = summary[key]
            with (staging / f"{key}.csv").open("x", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        draft = Path(scratch) / "report.md"
        draft.write_text(filled, encoding="utf8")
        if report.read_text(encoding="utf8") != template:
            raise ValueError("E18 report changed during diagnosis")
        staging.rename(out)
        draft.replace(report)
    print("V2.2-E18 SHA-256 OK, 3 decoders, 6 prior rows, 9 replay rows")


if __name__ == "__main__":
    main()
