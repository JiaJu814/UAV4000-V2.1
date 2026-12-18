"""Continuous 2D kinematics (vx, vy) and segment-to-circle collection geometry."""
import numpy as np
from .config import MAP_SPAN_M, DT_S, V_MAX_MS, A_MAX_MS2, PHYSICS_S


def trajectory(pos, velocity, action, dt=DT_S, vmax=V_MAX_MS, accel=A_MAX_MS2):
    """Hold a target velocity. Split exactly at the end of the acceleration ramp."""
    a = np.clip(np.asarray(action, dtype=float).reshape(2), -1, 1)
    if not np.isfinite(a).all() or min(dt, vmax, accel) <= 0:
        raise ValueError("finite action and positive motion parameters required")
    desired = vmax * a / max(1., np.linalg.norm(a))
    v0 = np.asarray(velocity, dtype=float)
    delta = desired - v0
    ramp = np.linalg.norm(delta) / accel
    acc = delta / ramp if ramp else np.zeros(2)
    times = np.linspace(0., dt, int(np.ceil(dt / PHYSICS_S)) + 1)
    if 1e-10 < ramp < dt and np.min(abs(times - ramp)) > 1e-10:
        times = np.sort(np.append(times, ramp))
    u = np.minimum(times, ramp)[:, None]
    raw = pos + u * (v0 + 0.5 * acc * u) + (times[:, None] - u) * desired
    points = np.clip(raw, 0., MAP_SPAN_M)
    wall = bool(np.any(points != raw))
    final = v0 + acc * dt if dt < ramp else desired.copy()
    # Hard map edges are simulator constraints, not a model of physical braking.
    final[(points[-1] <= 0) & (final < 0)] = 0
    final[(points[-1] >= MAP_SPAN_M) & (final > 0)] = 0
    return times, points, final, wall


def move(pos, action_xy, prev_vel=None, dt=DT_S, v_max=V_MAX_MS, a_max=A_MAX_MS2):
    v0 = np.zeros(2) if prev_vel is None else prev_vel
    _, points, final, wall = trajectory(pos, v0, action_xy, dt, v_max, a_max)
    return points[-1], final, float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), wall


def serve(times, points, targets, radius, left):
    """Mutate remaining seconds. Integrate one link over entry/exit events per chord."""
    reach = radius + np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    ids = np.flatnonzero((left > 0) & (np.linalg.norm(targets - points[0], axis=1) <= reach + 1e-8))
    if not len(ids):
        return 0.
    d = np.diff(points, axis=0)[:, None, :]
    q = points[:-1, None, :] - targets[ids]
    aa = (d*d).sum(axis=2)
    bb = (q*d).sum(axis=2)
    cc = (q*q).sum(axis=2) - radius**2
    root = np.sqrt(np.maximum(0., bb*bb - aa*cc))
    stationary = aa < 1e-18
    denom = np.where(stationary, 1., aa)
    start = np.where(stationary, 0., np.clip((-bb-root)/denom, 0., 1.))
    stop = np.where(stationary, (cc <= 1e-9).astype(float), np.clip((-bb+root)/denom, 0., 1.))
    total = 0.
    for j in np.flatnonzero((stop > start).any(axis=1)):
        edges = sorted(set(start[j]) | set(stop[j]))
        for lo, hi in zip(edges, edges[1:]):
            budget = (hi-lo) * (times[j+1]-times[j])
            candidates = [int(i) for k, i in enumerate(ids)
                          if start[j,k] <= lo and stop[j,k] >= hi and left[i] > 0]
            for i in sorted(candidates, key=lambda i: (left[i], i)):
                used = min(budget, left[i])
                total += used
                left[i] -= used
                if left[i] < 1e-10:
                    left[i] = 0.
                budget -= used
                if budget <= 0:
                    break
    return float(total)


def segment_point_distances(p0, p1, pts):
    """Exact minimum Euclidean distance from line segment [p0, p1] to each point in pts (N, 2)."""
    seg = p1 - p0
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq <= 1e-12:
        diff = pts - p0
        return np.hypot(diff[:, 0], diff[:, 1])
    t = np.clip(np.dot(pts - p0, seg) / seg_len_sq, 0.0, 1.0)
    proj = p0 + t[:, None] * seg[None, :]
    diff = pts - proj
    return np.hypot(diff[:, 0], diff[:, 1])


def hits(old_pos, new_pos, targets, mask, radius):
    """Return indices of uncollected targets whose circle (radius) intersects segment [old_pos, new_pos]."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return idx
    dists = segment_point_distances(
        np.asarray(old_pos, dtype=np.float64),
        np.asarray(new_pos, dtype=np.float64),
        targets[idx],
    )
    return idx[dists <= float(radius) + 1e-9]
