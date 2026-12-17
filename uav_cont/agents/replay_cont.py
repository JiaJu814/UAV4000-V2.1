"""Packed GPU/CPU replay buffer for continuous 2D actions (s:66, ns:66, a:2, r:1, t:1, tr:1)."""
import numpy as np
import torch


class ContinuousReplay:
    obs_dim = 66
    action_dim = 2
    columns = 2 * obs_dim + action_dim + 3  # 137 float32 per transition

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
        self.row[:66] = s
        self.row[66:132] = ns
        self.row[132:134] = a
        self.row[134] = float(r)
        self.row[135] = float(terminated)
        self.row[136] = float(truncated)
        self.data[self.pos].copy_(self.source)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        ids = self.rng.choice(self.size, size=batch_size, replace=False)
        indices = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        rows = self.data.index_select(0, indices)
        return (
            rows[:, :66],
            rows[:, 132:134],
            rows[:, 134],
            rows[:, 66:132],
            rows[:, 135],
            rows[:, 136],
        )
