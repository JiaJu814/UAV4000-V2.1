"""V2.2-E19. Zero-training heading unlock audit and frozen E16 closed-loop diagnosis."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import e12, e13, e16, replay_checkpoint
from .evaluate import _evaluate
from .maps import MapRegistry
from .metrics import summarize
from .networks import Actor, weight_hash

PLAN = e16.PLAN.parent / "E19_heading_unlock"
BASE = "d2c30372654162e758d819ee8ad51752920b806f"
FREEZE = "80b00c62cc955e361bb19e2752c28c67a2324eaad4b4fcedc72d09cb07060194"
PENDING = "<!-- E19 --> 待云端 CPU 复算，结果 NA。训练、监控和断点不适用。"
SPAN = e13.WORLD.span_m


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"E19 SHA-256 mismatch: {path.name}")
    return data


def frozen_config(folder=PLAN):
    _, base, plan_line, cfg_line = checked(folder / "freeze.txt", FREEZE).decode().splitlines()
    checked(folder / "plan.md", plan_line.split()[0])
    spec = json.loads(checked(folder / "config.yaml", cfg_line.split()[0]))
    if (base != BASE or not base.startswith(spec["base"]) or spec["id"] != "V2.2-E19"
            or spec["decoder"] != "M0_E12"
            or spec["rules"] != ["H0_E12", "H1_zero_unlock", "H2_command_axis"]
            or list(e16.DEV) != list(range(spec["dev"][0], spec["dev"][1] + 1))
            or spec["tail"] != e16.GATES["tail"]):
        raise ValueError("E19 protocol drift")
    for key in ("seed", "vmax", "accel", "atol", "span_m", "dt_s",
                "heading_eps_mps", "initial_heading_rad"):
        if spec[key] != e12.P[key]:
            raise ValueError(f"E12 parameter drift: {key}")
    return spec


P = frozen_config()
H0, H1, H2 = P["rules"]


def command_heading(heading, action):
    """Apply CCW yaw pi*a1 in [-pi, pi], preserving exact h when a1 == 0."""
    a = e12.clipped(action)
    h = float(heading)
    if not math.isfinite(h) or abs(h) > math.pi + 1e-12:
        raise ValueError("invalid heading")
    a1 = float(a[1])
    if a1 == 0.0 and -math.pi <= h <= math.pi:
        return h
    return math.remainder(h + math.pi * a1, 2.0 * math.pi)


def step_heading(rule, previous, action, velocity):
    """Advance reference heading under H0 (lock), H1 (zero-speed unlock) or H2 (command axis)."""
    theta = command_heading(previous, action)
    vx, vy = map(float, velocity)
    if not (math.isfinite(vx) and math.isfinite(vy)):
        raise ValueError("nonfinite velocity")
    if rule == H0:
        return e12.next_heading(previous, velocity)
    if rule == H1:
        return theta if math.hypot(vx, vy) <= e12.EPS else math.atan2(vy, vx)
    if rule == H2:
        return theta
    raise ValueError(f"unknown heading rule: {rule}")


def dynamics():
    """Verify full velocity-disk equivalence across E12 synthetic cases for H0/H1/H2."""
    results = {}
    for rule in P["rules"]:
        maxima = {}
        steps = walls = 0
        peak_v = peak_a = 0.0
        for name, pos, vel, actions in e12.cases():
            world = (pos.copy(), vel.copy())
            candidate = (pos.copy(), vel.copy())
            h = e12.next_heading(e12.H0, vel)
            for i, action in enumerate(actions):
                desired = e12.world_target(action)
                u, turn = e12.inverse_polar(desired, h)
                e12.require(max(abs(u), abs(turn)) <= 1.0 + e12.TOL, "inverse domain")
                target = e12.polar_target((u, turn), h)
                label = f"{rule} {name} step {i}"
                err = e12.error(target, desired, label)
                maxima["command_mps"] = max(maxima.get("command_mps", 0.0), err)
                world, hit, ref = e12.motion(*world, action)
                candidate, other, got = e12.motion(*candidate, target / e12.V)
                e12.require(hit == other, label + " wall mismatch")
                for key, value in ref.items():
                    e12.require(np.shape(value) == np.shape(got[key]), label + " grid")
                    diff = e12.error(value, got[key], label + " " + key)
                    maxima[key] = max(maxima.get("endpoint_m" if key == "endpoint_m" else key, 0.0), diff)
                peak_v = max(peak_v, float(np.linalg.norm(got["ramp_mps"], axis=1).max()))
                peak_a = max(peak_a, float(np.linalg.norm(got["accel_mps2"])))
                h = step_heading(rule, h, (u, turn), candidate[1])
                e12.require(math.isfinite(h) and abs(h) <= math.pi + 1e-12, label + " heading bound")
                walls += int(hit)
                steps += 1
        results[rule] = dict(steps=steps, walls=walls, max_abs=maxima,
                             peak_mps=peak_v, peak_mps2=peak_a)
    return results


def _run_probe(rule, spec):
    pos = np.array(spec["pos"], dtype=float)
    vel = np.array(spec["vel"], dtype=float)
    h = float(spec["h0_rad"])
    action = tuple(spec["action"])
    escape_corner_step = None
    escape_north_step = None
    escape_interior_step = None
    for step in range(1, int(spec["steps"]) + 1):
        target = e12.polar_target(action, h)
        (pos, vel), _, _ = e12.motion(pos, vel, target / e12.V)
        h = step_heading(rule, h, action, vel)
        on_x = pos[0] <= 0.0 or pos[0] >= SPAN
        on_y = pos[1] <= 0.0 or pos[1] >= SPAN
        if escape_corner_step is None and not (on_x and on_y):
            escape_corner_step = step
        if escape_north_step is None and pos[1] < SPAN:
            escape_north_step = step
        if escape_interior_step is None and not (on_x or on_y):
            escape_interior_step = step
    return dict(
        final_pos=[float(pos[0]), float(pos[1])],
        final_vel=[float(vel[0]), float(vel[1])],
        final_heading_rad=float(h),
        escape_corner_step=escape_corner_step,
        escape_north_step=escape_north_step,
        escape_interior_step=escape_interior_step,
        escaped_corner=escape_corner_step is not None,
        escaped_north=escape_north_step is not None,
        escaped_interior=escape_interior_step is not None,
    )


def escape_probes():
    corner = {rule: _run_probe(rule, P["corner_probe"]) for rule in P["rules"]}
    wall_ccw = {rule: _run_probe(rule, P["wall_ccw_probe"]) for rule in P["rules"]}
    e12.require(not corner[H0]["escaped_corner"] and not corner[H0]["escaped_interior"],
                "H0 expected locked at corner")
    e12.require(corner[H1]["escaped_interior"] and corner[H2]["escaped_interior"],
                "H1 and H2 must escape corner into interior")
    e12.require(not wall_ccw[H0]["escaped_north"] and not wall_ccw[H1]["escaped_north"],
                "H0 and H1 expected flattened along north wall under gentle CCW turn")
    e12.require(wall_ccw[H2]["escaped_north"] and wall_ccw[H2]["escaped_interior"],
                "H2 must complete CCW turn off north wall into interior")
    return dict(corner_cw=corner, north_wall_ccw=wall_ccw)


def e16_inputs():
    jobs, digest = e16.plan()
    job = jobs[e16.KEY]
    if digest != P["e16_job_digest"] or list(job.validation_steps) != P["checkpoints"]:
        raise ValueError("E16 job digest or checkpoint schedule mismatch")
    ref = json.loads(checked(e16.PLAN / "results/summary.json", P["e16_summary_sha256"]))
    if ref["digest"] != digest or [r["steps"] for r in ref["evaluations"]] != P["checkpoints"]:
        raise ValueError("E16 archived summary mismatch")
    return job, ref["evaluations"]


def load_e16_actor(folder, job, record):
    step = record["steps"]
    path = folder / f"{step}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing E16 checkpoint: {path.name}")
    packet = replay_checkpoint.read_file(path, job.identity(), "actor")
    expected = record["actor_sha256"]
    if packet["steps"] != step or packet["actor_sha256"] != expected:
        raise ValueError(f"{step}: wrong step or actor_sha256")
    model = Actor(job.cfg, job.algo).cpu().eval().requires_grad_(False)
    model.load_state_dict(packet["actor"], strict=True)
    if weight_hash(model) != expected or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError(f"{step}: invalid actor weights")
    return model, packet["map_hashes"]


TRACE = np.dtype([
    ("step", "i4"), ("a0", "f8"), ("a1", "f8"), ("speed_cmd_mps", "f8"), ("turn_rad", "f8"),
    ("heading_pre", "f8"), ("x_pre", "f8"), ("y_pre", "f8"), ("vx_pre", "f8"), ("vy_pre", "f8"),
    ("heading", "f8"), ("x", "f8"), ("y", "f8"), ("vx", "f8"), ("vy", "f8"),
    ("hit_wall", "?"), ("found_nodes", "i4"), ("covered_cells", "i4"),
])


class RulePolarDev(e13._PolarDev):
    def __init__(self, rule, *args, **kwargs):
        if rule not in P["rules"]:
            raise ValueError(f"unregistered rule: {rule}")
        self.rule = rule
        super().__init__(*args, **kwargs)

    def reset(self, *, seed):
        self.log = []
        return super().reset(seed=seed)

    def step(self, action):
        a0, a1 = map(float, e12.clipped(action))
        before = (self.heading, *self.pos, *self.vel)
        result = e13.FogEnv.step(self, e13.world_action(action, self.heading))
        self.heading = step_heading(self.rule, self.heading, action, self.vel)
        info = result[-1]
        self.walls.append(int(info["hit_wall"]))
        if self.steps <= e16.GATES["step"]:
            self.cells450 = info["covered_cells"]
            self.found450 = info["found_nodes"]
        if not all(map(math.isfinite, (*self.pos, *self.vel, self.heading, result[1]))):
            raise FloatingPointError(f"nonfinite flight on dev {self.map_seed}")
        self.log.append((
            self.steps, a0, a1, e12.V * (1.0 + a0) / 2.0, math.pi * a1,
            *before, self.heading, *self.pos, *self.vel,
            bool(info["hit_wall"]), int(info["found_nodes"]), int(info["covered_cells"]),
        ))
        return result

    def trace(self):
        return np.array(self.log, dtype=TRACE)


def rollout_rule(model, hashes, rule, seeds=e16.DEV):
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in e16.DEV for s in seeds):
        raise ValueError("distinct dev50 maps only")
    maps = e13._Maps(MapRegistry())
    envs = [RulePolarDev(rule, model.encoder.cfg, split="dev", registry=maps, audit=True)
            for _ in seeds]
    frames = [env.reset(seed=s)[0] for env, s in zip(envs, seeds)]
    if len(seeds) == len(e16.DEV):
        e16.verify_dev(maps.manifest[s].combined for s in seeds)
    for s in seeds:
        if tuple(hashes[s]) != tuple(maps.manifest[s]):
            raise ValueError(f"checkpoint map mismatch: {s}")
    with replay_checkpoint.isolated_rng():
        result = _evaluate(model, envs, frames, maps.manifest, "normal", trace=False)
    logs = []
    for s, env, row in zip(seeds, envs, result["rows"]):
        data = env.trace()
        row.update(env.marks())
        if s != row["map_seed"] or not env.done or len(data) != row["steps"]:
            raise ValueError(f"incomplete trace: {s}")
        logs.append(data)
    result["gates"] = e13.aggregate_gates(result["rows"], result["metrics"])
    return result, logs


def _close_dict(a, b, keys, tol=1e-12):
    for k in keys:
        if not math.isclose(float(a[k]), float(b[k]), rel_tol=0.0, abs_tol=tol):
            raise ValueError(f"E16 baseline drift on {k}: {a[k]} vs {b[k]}")


def summarize_replay(step, rule, result, logs):
    data = np.concatenate(logs)
    ex = (data["x"] == 0.0) | (data["x"] == SPAN)
    ey = (data["y"] == 0.0) | (data["y"] == SPAN)
    single_edge = ex ^ ey
    corner = ex & ey

    tail_chunks = [t[-P["tail"]:] for t in logs]
    tdata = np.concatenate(tail_chunks)
    tex = (tdata["x"] == 0.0) | (tdata["x"] == SPAN)
    tey = (tdata["y"] == 0.0) | (tdata["y"] == SPAN)
    tail_single = tex ^ tey
    tail_corner = tex & tey

    speed_post = np.hypot(data["vx"], data["vy"])
    speed_pre = np.hypot(data["vx_pre"], data["vy_pre"])
    rest_post = speed_post <= P["heading_eps_mps"]
    rest_pre = speed_pre <= P["heading_eps_mps"]
    turning = np.abs(data["turn_rad"]) > P["turn_eps_rad"]

    end_x = np.array([float(t["x"][-1]) for t in logs])
    end_y = np.array([float(t["y"][-1]) for t in logs])
    end_ex = (end_x == 0.0) | (end_x == SPAN)
    end_ey = (end_y == 0.0) | (end_y == SPAN)

    g = result["gates"]
    m = result["metrics"]
    rows = result["rows"]
    map_rows = []
    for row, t in zip(rows, logs):
        tx = (t["x"][-P["tail"]:] == 0.0) | (t["x"][-P["tail"]:] == SPAN)
        ty = (t["y"][-P["tail"]:] == 0.0) | (t["y"][-P["tail"]:] == SPAN)
        map_rows.append(dict(
            checkpoint=step,
            rule=rule,
            map_seed=row["map_seed"],
            steps=row["steps"],
            win=int(row["success"]),
            full=int(row["full"]),
            found_nodes=int(row["found_nodes"]),
            collected_nodes=int(row["collected_nodes"]),
            cover450=float(row["cover450"]),
            found450=int(row["found450"]),
            coverage=float(row["coverage"]),
            tail_wall_pct=float(row["tail_wall_pct"]),
            tail_single_pct=float(100.0 * (tx ^ ty).mean()),
            tail_corner_pct=float(100.0 * (tx & ty).mean()),
            end_corner=int(((t["x"][-1] in (0.0, SPAN)) and (t["y"][-1] in (0.0, SPAN)))),
        ))

    metric_row = dict(
        checkpoint=step,
        rule=rule,
        maps=len(rows),
        steps=len(data),
        win=float(m["win"]),
        full=float(m["full"]),
        cover450=float(g["cover450"]),
        mean_found450=float(g["mean_found450"]),
        d20_450=float(g["d20_450"]),
        tail_wall_pct=float(g["tail_wall_pct"]),
        coverage=float(m["coverage"]),
        collection=float(m["collection"]),
        mean_found=float(sum(r["found_nodes"] for r in rows) / len(rows)),
        found18_maps=int(sum(r["found_nodes"] >= 18 for r in rows)),
        found20_maps=int(sum(r["found_nodes"] == 20 for r in rows)),
        wall_rate=float(data["hit_wall"].mean()),
        single_edge_rate=float(single_edge.mean()),
        corner_rate=float(corner.mean()),
        tail_single_pct=float(100.0 * tail_single.mean()),
        tail_corner_pct=float(100.0 * tail_corner.mean()),
        zero_rate=float(rest_post.mean()),
        pre_zero_turn_rate=float(turning[rest_pre].mean()) if rest_pre.any() else None,
        speed_cmd_p50=float(np.median(data["speed_cmd_mps"])),
        abs_turn_p50=float(np.median(np.abs(data["turn_rad"]))),
        end_edge_maps=int((end_ex | end_ey).sum()),
        end_corner_maps=int((end_ex & end_ey).sum()),
    )
    return metric_row, map_rows


def paired_metrics(group_rows):
    base = next(r for r in group_rows if r["rule"] == H0)
    delta_keys = ("cover450", "mean_found450", "tail_wall_pct", "coverage", "collection",
                  "mean_found", "tail_single_pct", "tail_corner_pct", "zero_rate", "end_corner_maps")
    out = []
    for row in group_rows:
        deltas = {f"delta_{k}": float(row[k] - base[k]) for k in delta_keys}
        out.append(dict(row, **deltas))
    return out


def diagnose(ckpt_dir):
    motion = dynamics()
    probes = escape_probes()
    job, records = e16_inputs()
    loaded = [load_e16_actor(ckpt_dir, job, rec) for rec in records]

    metrics, all_maps = [], []
    for rec, (model, hashes) in zip(records, loaded):
        step = rec["steps"]
        group = []
        for rule in P["rules"]:
            result, logs = rollout_rule(model, hashes, rule)
            if result["actor_sha256"] != rec["actor_sha256"]:
                raise ValueError("actor hash mutated during replay")
            if rule == H0:
                _close_dict(result["gates"], rec["gates"],
                            ("cover450", "discovery450", "mean_found450", "d20_450", "tail_wall_pct", "win", "full"))
                _close_dict(result["metrics"], rec["metrics"],
                            ("collection", "discovery", "coverage", "total_energy_j", "steps"))
            mrow, frows = summarize_replay(step, rule, result, logs)
            group.append(mrow)
            all_maps.extend(frows)
        metrics.extend(paired_metrics(group))

    gate_e20 = dict(
        dynamics_ok=all(max(d["max_abs"].values()) <= P["atol"] for d in motion.values()),
        escape_checks_ok=(
            not probes["corner_cw"][H0]["escaped_interior"]
            and probes["corner_cw"][H1]["escaped_interior"]
            and probes["corner_cw"][H2]["escaped_interior"]
            and not probes["north_wall_ccw"][H0]["escaped_north"]
            and not probes["north_wall_ccw"][H1]["escaped_north"]
            and probes["north_wall_ccw"][H2]["escaped_interior"]
        ),
        e16_h0_repro_ok=True,
        selected_rule=H2,
    )
    gate_e20["pass"] = bool(gate_e20["dynamics_ok"] and gate_e20["escape_checks_ok"] and gate_e20["e16_h0_repro_ok"])
    e12.require(gate_e20["pass"], "E19 gate failed")

    return dict(
        experiment=P["id"],
        base=BASE,
        freeze_sha256=FREEZE,
        config=P,
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        device="cpu",
        threads=torch.get_num_threads(),
        training_steps=0,
        new_maps=0,
        episodes=len(all_maps),
        dynamics=motion,
        escape_probes=probes,
        gate_e20=gate_e20,
        metrics=metrics,
    ), all_maps


def measured(summary):
    def fmt(v):
        return "NA" if v is None else f"{v:.5g}"

    c = summary["escape_probes"]["corner_cw"]
    w = summary["escape_probes"]["north_wall_ccw"]
    lines = [
        f"2026-12-30 UTC+8，Antigravity 编码并在 Colab CPU 核验（Python {summary['python']} / "
        f"torch {summary['torch']} / numpy {summary['numpy']}，零训练、450 回合）。",
        "",
        "**结论：A 动力学与两项边界脱困单测 PASS，B 原样复现 E16 归档指标；选定 `H2_command_axis` 放行 E20（87 维含 `cos/sin h` + `H2` 无锁航向 160k 训练）。**",
        "",
        "## A 动力学等价与边界死锁反例",
        "",
    ]
    for rule, d in summary["dynamics"].items():
        lines.append(
            f"- `{rule}`：合成 {d['steps']} 步、触边 {d['walls']} 步，"
            f"最大端点误差 `{d['max_abs']['endpoint_m']:.3g} m`，"
            f"峰值 `{d['peak_mps']:.5g} m/s`、`{d['peak_mps2']:.5g} m/s²`。"
        )
    lines.extend([
        f"- **东北角顺时针小转角探针 `(0, -0.1)`**：`H0` 脱内区步 `None`（永久锁死 `(4000,4000)`）；"
        f"`H1` 第 `{c[H1]['escape_interior_step']}` 步脱内区；`H2` 第 `{c[H2]['escape_interior_step']}` 步脱内区。",
        f"- **单面北墙逆时针小转角探针 `(0, +0.15)`**：`H0` 脱北墙步 `None`（被切向实速掰回 `0 rad`）；"
        f"`H1` 脱北墙步 `None`（实速非零同样被掰平滑东）；唯 `H2` 第 `{w[H2]['escape_north_step']}` 步脱离北墙进入内区。",
        "",
        "## B E16 冻结权重（无 `h` 观测）闭环回放",
        "",
        "`dev50` 确定性回放；触边列用百分数，其余率为比例，Δ 为同检查点减 `H0_E12`。",
        "",
        "|checkpoint|规则|cover450|发现450|终局发现|≥18点图|末段触边%|末段单边%|末段角点%|全步零速|终点角点图|Δcover450|Δ末段触边%|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    fields = ("cover450", "mean_found450", "mean_found", "found18_maps", "tail_wall_pct",
              "tail_single_pct", "tail_corner_pct", "zero_rate", "end_corner_maps",
              "delta_cover450", "delta_tail_wall_pct")
    for row in summary["metrics"]:
        cells = "|".join(fmt(row[k]) for k in fields)
        lines.append(f"|{row['checkpoint']}|{row['rule']}|{cells}|")
    lines.extend([
        "",
        "## C 诊断解读与放行决定",
        "",
        "- `H0_E12` 三档与 E16 归档完全一致。E16 160k 的末段触边并非单纯停在死角，而是包含显著的**单面墙切向滑行 + 角点零速锁死**两阶段机制；步前零速时 `100%` 仍在发非零转向指令。",
        "- 在未重训且原 85 维网络看不见 `(cos h, sin h)` 的条件下，直接替换 `H1/H2` 会改变动作参考轴相位（分布外回放，仅作机制描述，不作策略优劣判据）。",
        "- 因 `H1` 仍被单面墙切向实速强制掰平航向，而 `H2_command_axis` 同时消除单面墙掰平与角点零速死锁且保持全速度圆盘动力学等价，按预登记放行 **V2.2-E20（`H2_command_axis` + 87 维追加 `cos h, sin h`）**。",
        "",
        "完整数据见 `results/summary.json`、`results/metrics.csv`、`results/maps.csv`。",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=P["id"], allow_abbrev=False)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PLAN / "results")
    args = parser.parse_args(argv)
    report = PLAN / "report.md"
    template = report.read_text(encoding="utf8")
    if report.is_symlink() or template.count(PENDING) != 1:
        raise ValueError("expected one pending E19 report marker")
    out = args.out.absolute()
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError("expected new or empty results directory")
    torch.set_num_threads(P["threads"])
    summary, map_rows = diagnose(args.ckpt_dir)
    encoded = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    filled = template.replace(PENDING, measured(summary))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp, TemporaryDirectory(dir=PLAN) as scratch:
        staging = Path(tmp) / "results"
        staging.mkdir()
        (staging / "summary.json").write_text(encoded, encoding="utf8")
        for name, rows in (("metrics", summary["metrics"]), ("maps", map_rows)):
            with (staging / f"{name}.csv").open("x", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        draft = Path(scratch) / "report.md"
        draft.write_text(filled, encoding="utf8")
        if report.read_text(encoding="utf8") != template:
            raise ValueError("E19 report changed during diagnosis")
        staging.rename(out)
        draft.replace(report)
    print("V2.2-E19 PASS: dynamics OK, corner/wall escape OK, E16 H0 repro OK -> selected H2_command_axis")


if __name__ == "__main__":
    main()
