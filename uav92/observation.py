import numpy as np
from .config import GRID_SIZE
from .energy import return_cost

def encode(pos, targets, mask, remaining, spec):
    out = np.zeros(64, dtype=np.float32)
    out[0:2] = np.asarray(pos) / (GRID_SIZE - 1)
    out[2] = max(0.0, remaining / spec.task_available_energy_j)
    out[3] = return_cost(spec, pos) / spec.task_available_energy_j
    out[4:44] = ((targets - pos) * mask[:, None] / (GRID_SIZE - 1)).flatten()
    out[44:64] = mask
    return encode_direction(out)


def nearest_first(obs):
    """Keep all 64 fields; stable ties preserve the original node index."""
    out = np.array(obs[:64], dtype=np.float32, copy=True)
    xy = out[4:44].reshape(20, 2).copy()
    mask = out[44:64].copy()
    distance = np.abs(np.rint(xy * (GRID_SIZE - 1))).sum(axis=1)
    distance[mask == 0] = np.inf
    order = np.argsort(distance, kind='stable')
    out[4:44] = xy[order].ravel()
    out[44:64] = mask[order]
    return out


def encode_direction(obs, enabled=True):
    """Append sign(dx), sign(dy); a zero-padded control has the same shape.

    Select the nearest uncollected node with original-index tie breaking before
    sorting. After collection, the goal is the base. No action is prescribed.
    """
    ordered = nearest_first(obs)
    if enabled:
        delta = ordered[4:6] if ordered[44] > 0 else -ordered[:2]
        direction = np.sign(delta)
    else:
        direction = np.zeros(2, dtype=np.float32)
    return np.concatenate((ordered, direction)).astype(np.float32)
