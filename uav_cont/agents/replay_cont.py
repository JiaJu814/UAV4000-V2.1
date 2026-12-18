"""Packed GPU/CPU replay buffer for continuous 2D actions (s:68, ns:68, a:2, r:1, t:1, tr:1)."""
import numpy as np
import torch
from ..config import OBS_DIM


class ContinuousReplay:
    obs_dim = OBS_DIM
    action_dim = 2
    columns = 2 * obs_dim + action_dim + 3  # 141 float32 per transition

    def __init__(self, capacity: int, seed: int, device: str = "cpu"):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.pos = 0
        self.size = 0
        self.data = torch.empty((self.capacity, self.columns), device=self.device, dtype=torch.float32)
        self.row = np.empty(self.columns, dtype=np.float32)
        self.source = torch.from_numpy(self.row)

    def __len__(self) -> int:
        return self.size

    def add(self, s, a, r, ns, terminated, truncated):
        self.row[:OBS_DIM] = s
        self.row[OBS_DIM:2*OBS_DIM] = ns
        self.row[2*OBS_DIM:2*OBS_DIM + 2] = a
        self.row[2*OBS_DIM + 2] = float(r)
        self.row[2*OBS_DIM + 3] = float(terminated)
        self.row[2*OBS_DIM + 4] = float(truncated)
        self.data[self.pos].copy_(self.source)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        ids = self.rng.choice(self.size, size=batch_size, replace=False)
        indices = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        rows = self.data.index_select(0, indices)
        return (
            rows[:, :OBS_DIM],
            rows[:, 2*OBS_DIM:2*OBS_DIM + 2],
            rows[:, 2*OBS_DIM + 2],
            rows[:, OBS_DIM:2*OBS_DIM],
            rows[:, 2*OBS_DIM + 3],
            rows[:, 2*OBS_DIM + 4],
        )
