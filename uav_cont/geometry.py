"""Continuous 2D kinematics (vx, vy) and segment-to-circle collection geometry."""
import numpy as np
from .config import MAP_SPAN_M, DT_S, V_MAX_MS, A_MAX_MS2


def action_to_velocity(action_xy, prev_vel=None, v_max=V_MAX_MS, a_max=A_MAX_MS2, dt=DT_S):
    """Map normalized action (ax, ay) in [-1, 1]^2 into feasible velocity disk ||v|| <= v_max."""
    a = np.asarray(action_xy, dtype=np.float64).reshape(2)
    a = np.clip(a, -1.0, 1.0)
    norm = float(np.hypot(a[0], a[1]))
    if norm > 1.0:
        a = a / norm
    vel = a * float(v_max)

    if a_max is not None and prev_vel is not None:
        prev = np.asarray(prev_vel, dtype=np.float64).reshape(2)
        dv = vel - prev
        dv_norm = float(np.hypot(dv[0], dv[1]))
        max_dv = float(a_max) * float(dt)
        if dv_norm > max_dv and dv_norm > 0.0:
            vel = prev + dv * (max_dv / dv_norm)
    return vel


def move(pos, action_xy, prev_vel=None, dt=DT_S, v_max=V_MAX_MS, a_max=A_MAX_MS2):
    """Advance UAV position continuously with boundary clipping.

    Returns:
        new_pos: (2,) float64 array in [0, MAP_SPAN_M]^2
        vel: (2,) float64 actual velocity vector (m/s)
        dist_m: float actual displacement distance (m)
        hit_wall: bool whether boundary clipping occurred
    """
    p0 = np.asarray(pos, dtype=np.float64).reshape(2)
    vel = action_to_velocity(action_xy, prev_vel=prev_vel, v_max=v_max, a_max=a_max, dt=dt)
    raw = p0 + vel * float(dt)
    clipped = np.clip(raw, 0.0, MAP_SPAN_M)
    hit_wall = bool(np.any(raw < 0.0) or np.any(raw > MAP_SPAN_M))
    disp = clipped - p0
    dist_m = float(np.hypot(disp[0], disp[1]))
    actual_vel = disp / float(dt) if dt > 0 else np.zeros(2, dtype=np.float64)
    return clipped, actual_vel, dist_m, hit_wall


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
