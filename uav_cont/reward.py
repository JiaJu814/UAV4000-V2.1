"""Reward terms for continuous 2D UAV environment (scale-aligned with uav92)."""
import numpy as np
from .config import COLLECT_REWARD, ENERGY_WEIGHT, SHAPING, SHAPING_UNIT_M, WALL


def nearest(pos, targets, mask):
    """Return nearest uncollected target (Euclidean distance, stable tie-break) or base (0, 0)."""
    if not np.any(mask):
        return np.zeros(2, dtype=np.float64)
    idx = np.flatnonzero(mask)
    diff = targets[idx] - np.asarray(pos, dtype=np.float64)
    d = np.hypot(diff[:, 0], diff[:, 1])
    return targets[idx[int(np.argmin(d))]]


def reward_terms(old_pos, new_pos, targets, old_mask, k, cost, hit_wall, terminal_bonus):
    tgt = nearest(old_pos, targets, old_mask)
    old_dist = float(np.hypot(old_pos[0] - tgt[0], old_pos[1] - tgt[1]))
    new_dist = float(np.hypot(new_pos[0] - tgt[0], new_pos[1] - tgt[1]))
    return {
        "collect": COLLECT_REWARD * int(k),
        "energy": -ENERGY_WEIGHT * float(cost),
        "shaping": SHAPING * (old_dist - new_dist) / SHAPING_UNIT_M,
        "wall": WALL if hit_wall else 0.0,
        "terminal": float(terminal_bonus),
    }
