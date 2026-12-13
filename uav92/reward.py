import numpy as np
from .config import COLLECT_REWARD, ENERGY_WEIGHT, SHAPING, WALL

def nearest(pos, targets, mask):
    if not np.any(mask):
        return (0, 0)
    idx = np.flatnonzero(mask)
    d = np.abs(targets[idx, 0] - pos[0]) + np.abs(targets[idx, 1] - pos[1])
    return tuple(targets[idx[np.argmin(d)]])

def reward_terms(old, pos, targets, old_mask, k, cost, hit_wall, terminal):
    tgt = nearest(old, targets, old_mask)
    old_dist = abs(old[0] - tgt[0]) + abs(old[1] - tgt[1])
    new_dist = abs(pos[0] - tgt[0]) + abs(pos[1] - tgt[1])
    return {
        "collect": COLLECT_REWARD * k,
        "energy": -ENERGY_WEIGHT * cost,
        "shaping": SHAPING * (old_dist - new_dist),
        "wall": WALL if hit_wall else 0.0,
        "terminal": terminal,
    }
