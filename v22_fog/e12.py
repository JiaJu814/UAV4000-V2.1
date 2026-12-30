"""E12 CPU-only action audit. Only fill the pending E12 report on CLI success."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from uav_cont.geometry import trajectory
from .config import WORLD
from .fog_env import FogEnv
from .networks import Actor, Encoder, weight_hash
from .sense import SenseConfig

FOLDER = Path(__file__).resolve().parents[1] / "experiments/V2.2/E12_action_space"


def frozen_config():
    lines = (FOLDER / "freeze.txt").read_text(encoding="utf8").splitlines()
    for name, line in zip(("plan.md", "config.yaml"), lines[2:4]):
        if hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() != line.split()[0]:
            raise ValueError(f"E12 freeze mismatch: {name}")
    cfg = json.loads((FOLDER / "config.yaml").read_text(encoding="utf8"))
    if len(lines) != 4 or not lines[1].startswith(cfg["base"]):
        raise ValueError("invalid E12 freeze")
    for key in ("span_m", "dt_s", "physics_s", "vmax", "accel"):
        if getattr(WORLD, key) != cfg[key]:
            raise ValueError(f"physics drift: {key}")
    return cfg


P = frozen_config()
V, A, DT = WORLD.vmax, WORLD.accel, WORLD.dt_s
EPS, TOL = P["heading_eps_mps"], P["atol"]
H0 = P["initial_heading_rad"]


def clipped(action):
    a = np.asarray(action, dtype=float)
    if a.shape[-1:] != (2,) or not np.isfinite(a).all():
        raise ValueError("expected finite pairs")
    return np.clip(a, -1., 1.)


def world_target(action):
    """Physical target in m/s after trajectory's square-to-disk projection."""
    a = clipped(action)
    return V * a / np.maximum(1., np.linalg.norm(a, axis=-1, keepdims=True))


def polar_target(action, heading=H0):
    """Speed fraction (1+a0)/2, CCW turn pi*a1 from the last moving heading."""
    a = clipped(action)
    if not math.isfinite(heading):
        raise ValueError("nonfinite heading")
    speed = V * (1. + a[..., 0]) / 2.
    theta = heading + math.pi * a[..., 1]
    # Exact cardinal directions must not manufacture a wall hit at a tangent.
    x = np.where(np.remainder(theta, math.pi) == math.pi/2, 0., np.cos(theta))
    y = np.where(np.remainder(theta, math.pi) == 0., 0., np.sin(theta))
    return speed[..., None] * np.stack((x, y), axis=-1)


def next_heading(previous, velocity):
    vx, vy = velocity
    if not np.isfinite([previous, vx, vy]).all():
        raise ValueError("nonfinite state")
    return previous if math.hypot(vx, vy) <= EPS else math.atan2(vy, vx)


def inverse_polar(target, heading):
    """Construct a polar witness for a physical world target."""
    speed = math.hypot(*target)
    turn = math.remainder(math.atan2(target[1], target[0]) - heading, 2*math.pi)
    return (2*speed/V - 1., turn/math.pi if speed else 0.)


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def error(a, b, label):
    delta = float(np.max(np.abs(np.asarray(a) - b)))
    require(delta <= TOL, f"{label}: {delta}")
    return delta


def motion(pos, vel, action):
    """Run production physics. Independently check its free ramp and hard walls."""
    t, path, end, wall = trajectory(pos, vel, action, DT, V, A)
    target = world_target(action)
    dv = target - vel
    ramp = float(np.linalg.norm(dv)) / A
    require(t[0] == 0 and t[-1] == DT and np.all(np.diff(t) > 0), "time grid")
    if ramp < DT:
        require(np.min(abs(t-ramp)) <= 1e-10, "missing ramp knot")
    u = np.minimum(t, ramp)[:, None]
    gain = dv / ramp if ramp else np.zeros(2)
    free_v = vel + u * gain
    raw = pos + (vel + free_v) * u / 2 + (t[:, None] - u) * target
    expected = np.clip(raw, 0., WORLD.span_m)
    error(path, expected, "integrated ramp")
    require(np.all((path >= 0) & (path <= WORLD.span_m)), "map bounds")
    if not wall:
        error(raw, path, "unflagged clipping")
    last = free_v[-1].copy()
    last[((path[-1] == 0) & (last < 0)) |
         ((path[-1] == WORLD.span_m) & (last > 0))] = 0.
    error(end, last, "terminal wall velocity")
    peak = max(np.linalg.norm(free_v, axis=1).max(), np.linalg.norm(end),
               np.linalg.norm(target))
    require(peak <= V + TOL and np.linalg.norm(gain) <= A + TOL, "motion limits")
    return (path[-1].copy(), end), wall, dict(
        target_mps=target, time_s=t, path_m=path, endpoint_m=path[-1],
        final_mps=end, ramp_s=ramp, ramp_mps=free_v, accel_mps2=gain)


def cases():
    rng = np.random.default_rng(P["seed"])
    center = np.full(2, WORLD.span_m/2)
    for i in range(P["random_sequences"]):
        yield f"random-{i}", center, np.zeros(2), rng.uniform(-1, 1, (P["steps"], 2))
    for axis in range(2):
        for side in (-1, 1):
            out = np.eye(2)[axis] * side
            start = center + out * WORLD.span_m/2
            yield f"edge-{axis}-{side}", start, V*out, [out, -out, out, out]
    for corner in ((-1,-1), (-1,1), (1,-1), (1,1)):
        out = np.array(corner, float)
        yield f"corner-{corner}", center*(1+out), np.zeros(2), [out, -out, out, out]
    yield "short-ramp", center, np.zeros(2), [(0,0), (1e-12,0), (.123,0), (-1,0)]
    yield "reversal", center, np.array([V,0.]), [(-1,0)] * 4


def dynamics():
    maxima = {}
    speed_peak = accel_peak = 0.
    steps = walls = 0
    for name, pos, vel, actions in cases():
        world = (pos.copy(), vel.copy())
        polar = (pos.copy(), vel.copy())
        h = next_heading(H0, vel)
        for i, a in enumerate(actions):
            label = f"{name} step {i}"
            b = inverse_polar(world_target(a), h)
            require(max(map(abs, b)) <= 1 + TOL, label + " inverse")
            target = polar_target(b, h)
            require(np.linalg.norm(target) <= V + TOL, label + " polar disk")
            world, hit, ref = motion(*world, a)
            polar, other_hit, got = motion(*polar, target / V)
            require(hit == other_hit, label + " wall mismatch")
            if i == 0 and name.startswith(("edge", "corner")):
                require(hit, label + " expected wall")
                error(polar[0], pos, label + " wall position")
                error(polar[1], 0., label + " outward speed")
            for key, value in ref.items():
                require(np.shape(value) == np.shape(got[key]), label + " knot count")
                diff = error(value, got[key], label + " " + key)
                maxima[key] = max(maxima.get(key, 0.), diff)
            for arm in (ref, got):
                speed_peak = max(speed_peak, float(np.linalg.norm(arm["ramp_mps"], axis=1).max()))
                accel_peak = max(accel_peak, float(np.linalg.norm(arm["accel_mps2"])))
            h = next_heading(h, polar[1])
            steps += 1
            walls += int(hit)
    return dict(steps=steps, walls=walls, max_abs=maxima,
                peak_mps=speed_peak, peak_mps2=accel_peak)


def heading_checks():
    """Probe the angular seam separately from the low-speed convention."""
    pos, vel = np.zeros(2), np.zeros(2)
    h = H0
    require(h == 0., "initial heading")
    for turn in (-1., .5, 1.):
        (pos, vel), hit, _ = motion(pos, vel, polar_target((-1., turn), h)/V)
        h = next_heading(h, vel)
        require(not hit and h == H0 and not pos.any() and not vel.any(), "rest turn")
    for sign in (-1., 1.):
        for s in (1., math.tanh(10.), 1.1):
            target = polar_target((s, sign*s), h)
            bounded = min(s, 1.)
            gap = math.pi * (1-bounded)
            ref = (1+bounded)/2 * np.array([-math.cos(gap), sign*math.sin(gap)])
            error(target, V*ref, "near pi")
            _, hit, got = motion(pos, vel, target/V)
            _, wall, expected = motion(pos, vel, ref)
            require(hit == wall, "seam wall")
            for key in expected:
                error(expected[key], got[key], "seam " + key)
    h = next_heading(h, (0., 1.))
    require(h == math.pi/2, "moving heading")
    for speed in (0., EPS/2, EPS):
        require(next_heading(h, (0., -speed)) == h, "heading hold")
    updated = next_heading(h, (0., -np.nextafter(EPS, math.inf)))
    require(updated == -math.pi/2, "heading update")
    seam = error(polar_target((1, -1), h), polar_target((1, 1), h), "pi seam")
    return dict(rest_m=float(np.linalg.norm(pos)), seam_mps=seam,
                threshold_jump_rad=abs(updated-h))


def distribution(targets):
    """Speed quantiles in m/s. Angular TV and occupied bins exclude rest."""
    speed = np.linalg.norm(targets, axis=1)
    require(np.isfinite(speed).all() and speed.max() <= V + TOL, "prior speeds")
    moving = speed > P["zero_mps"]
    require(moving.any(), "undefined angles")
    x, y = targets[moving].T
    theta = np.arctan2(y, x) % (2*math.pi)
    nr, na = P["radius_bins"], P["angle_bins"]
    hist, _, _ = np.histogram2d(np.minimum(speed[moving], V), theta,
                                bins=(nr, na), range=((0., V), (0., 2*math.pi)))
    require(hist.sum() == moving.sum(), "lost prior samples")
    return dict(q_mps=np.quantile(speed, P["quantiles"]).tolist(),
                angle_tv=float(abs(hist.sum(0)/hist.sum() - 1/na).sum()/2),
                zero=float((~moving).mean()),
                saturated=float((speed >= P["saturated_mps"]).mean()),
                coverage=float(np.count_nonzero(hist)/hist.size))


def layer_norms(model):
    return [(name, tuple(m.normalized_shape), m.eps, m.elementwise_affine)
            for name, m in model.named_modules() if isinstance(m, torch.nn.LayerNorm)]


@torch.no_grad()
def policy_checks():
    """E: independent, identically seeded initializations. Only use the public Frame."""
    cfg = SenseConfig(P["mode"], observation=P["observation"])
    for key in ("drone", "radius_m", "horizon"):
        require(getattr(cfg, key) == P[key], key)
    require(cfg.world.obs_dim == P["obs_dim"] and
            cfg.network.ppo_log_std == P["ppo_log_std"] and
            list(cfg.network.ppo_clamp) == P["ppo_clamp"], "PPO config")
    env = FogEnv(cfg, split="dev")
    frame, _ = env.reset(seed=P["reset_dev"])
    inputs = tuple(torch.from_numpy(x).unsqueeze(0) for x in frame)

    def initial():
        torch.default_generator.manual_seed(P["seed"])
        actor = Actor(cfg, "PPO").cpu().eval()
        hidden = actor.encoder(*inputs)
        dist = actor.dist(*inputs)
        raw = dist.sample((P["samples"],))[:, 0, :]
        return actor, hidden, dist, raw

    with torch.random.fork_rng(devices=[]):
        left, h1, d1, z1 = initial()
        right, h2, d2, z2 = initial()
    require(type(left.encoder) is type(right.encoder) is Encoder and
            type(left.mean) is type(right.mean) is torch.nn.Linear and
            left.mean.out_features == 2, "PPO modules")
    require(layer_norms(left) == layer_norms(right), "LayerNorm")
    a, b = left.state_dict(), right.state_dict()
    require(a.keys() == b.keys(), "state keys")

    def identical(x, y, name):
        require(x.shape == y.shape and x.dtype == y.dtype and
                torch.isfinite(x).all().item() and torch.equal(x, y), name)

    for key in a:
        identical(a[key], b[key], key)
    identical(h1, h2, "encoder features")
    identical(left.mean(h1), right.mean(h2), "actor head")
    identical(left(*inputs), d1.loc, "PPO tanh mean")
    identical(d1.loc, d2.loc, "mean")
    identical(d1.scale, d2.scale, "std")
    identical(z1, z2, "paired Normal draws")
    evidence = dict(state_keys=len(a), weights=weight_hash(left),
                    layer_norm=layer_norms(left), hidden_dim=h1.shape[-1],
                    hidden_max_abs=(h1-h2).abs().max().item(),
                    mean=d1.loc[0].tolist(), std=d1.scale[0].tolist(),
                    map_hashes=env.registry.manifest[P["reset_dev"]]._asdict())
    return evidence, z1


def priors(raw):
    """D: identical paired draws per prior, before integrating any motion."""
    rng = np.random.default_rng(P["seed"])
    actions = dict(uniform=rng.uniform(-1., 1., (P["samples"], 2)),
                   ppo_tanh=raw.tanh().numpy(), ppo_clip=raw.clamp(-1., 1.).numpy())
    require(list(actions) == P["priors"], "prior list")
    result = {}
    for name, a in actions.items():
        require(a.shape == (P["samples"], 2), "sample count")
        world = distribution(world_target(a))
        polar = distribution(polar_target(a))
        delta = {key: (np.asarray(polar[key]) - world[key]).tolist() for key in world}
        result[name] = dict(world=world, polar=polar, polar_minus_world=delta)
    return result


def measured_block(ab, c, d, e):
    err = ab["max_abs"]
    rows = [
        f"A 通过，{ab['steps']} 步。最大绝对误差为端点 {err['endpoint_m']:.3g} m、"
        f"末速 {err['final_mps']:.3g} m/s、斜坡时长 {err['ramp_s']:.3g} s、"
        f"加速度 {err['accel_mps2']:.3g} m/s²。",
        f"B 通过，触边 {ab['walls']} 步，峰值 {ab['peak_mps']:.6g} m/s、"
        f"{ab['peak_mps2']:.6g} m/s²。",
        f"C 通过，静止位移 {c['rest_m']:.3g} m，角缝差 {c['seam_mps']:.3g} m/s，"
        f"跨阈值反向跳变 {c['threshold_jump_rad']:.5g} rad。",
        f"E 通过，{e['state_keys']} 个状态键，LayerNorm {len(e['layer_norm'])} 层，"
        f"隐层最大差 {e['hidden_max_abs']:.3g}。",
        "D 各行依次为速度 P05/P50/P95（m/s）、角度 TV、零速率、饱和率、占格率。",
    ]
    table = []
    for name, arms in d.items():
        for arm in ("world", "polar"):
            s = arms[arm]
            values = [*s["q_mps"], s["angle_tv"], s["zero"], s["saturated"], s["coverage"]]
            table.append(f"{name} {arm} " + " ".join(f"{x:.4g}" for x in values))
    return "\n\n".join(rows) + "\n\n~~~text\n" + "\n".join(table) + "\n~~~"


def main():
    torch.set_num_threads(1)
    print(json.dumps(dict(id=P["id"], seed=P["seed"], device="cpu",
                          numpy=np.__version__, torch=torch.__version__)), flush=True)
    ab = dynamics()
    print(json.dumps({"AB": ab}, allow_nan=False), flush=True)
    c = heading_checks()
    print(json.dumps({"C": c}, allow_nan=False), flush=True)
    evidence, raw = policy_checks()
    print(json.dumps({"E": evidence}, allow_nan=False), flush=True)
    d = priors(raw)
    print(json.dumps({"D": d}, allow_nan=False), flush=True)
    report = FOLDER / "report.md"
    pending = "<!-- E12 --> A–E 数值均为 NA，待 Hermes 云端 CPU 复算。"
    original = report.read_text(encoding="utf8")
    if original.count(pending) == 1:
        report.write_text(original.replace(pending, measured_block(ab, c, d, evidence)),
                          encoding="utf8")


if __name__ == "__main__":
    main()
