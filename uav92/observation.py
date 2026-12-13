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
    return out
