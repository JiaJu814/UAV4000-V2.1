import numpy as np
from .config import GRID_SIZE, STEP_M, ACTIONS

def move(pos, action):
    if not isinstance(action, (int, np.integer)) or not 0 <= action < len(ACTIONS):
        raise ValueError(f"Invalid action: {action}")
    dx, dy = ACTIONS[action]
    nx, ny = pos[0] + dx, pos[1] + dy
    if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
        return pos, True
    return (nx, ny), False

def hits(pos, targets, mask, radius):
    px, py = pos
    tx, ty = targets[:, 0], targets[:, 1]
    dist_sq = (tx - px) ** 2 + (ty - py) ** 2
    valid = (mask == 1) & (dist_sq * STEP_M ** 2 <= radius ** 2)
    return np.flatnonzero(valid)
