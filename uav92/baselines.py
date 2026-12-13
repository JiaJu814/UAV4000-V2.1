import numpy as np
from .config import GRID_SIZE

class Greedy:
    def act(self, obs, explore=False):
        pos = obs[:2]
        targets = obs[4:44].reshape(20, 2)
        mask = obs[44:64]
        valid = np.where(mask > 0)[0]
        if len(valid) == 0:
            delta = -pos
        else:
            d = np.abs(np.rint(targets[valid] * (GRID_SIZE - 1)))
            idx = valid[np.argmin(d.sum(axis=1))]
            delta = targets[idx]
        dx, dy = delta
        if dx != 0:
            return 0 if dx > 0 else 2
        else:
            return 3 if dy > 0 else 1
