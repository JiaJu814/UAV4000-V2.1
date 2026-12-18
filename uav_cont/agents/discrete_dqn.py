"""Discrete-direction DoubleDQN baseline operating inside the continuous 2D environment."""
import copy
import math
import numpy as np
import torch
from ..config import OBS_DIM
from torch.nn import functional as F
from .networks import DiscreteQNet


def direction_table(n_dirs: int = 8) -> np.ndarray:
    """Return (n_dirs, 2) unit velocity directions evenly spaced on the circle."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_dirs, endpoint=False)
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)


class DiscreteReplay:
    obs_dim = OBS_DIM
    columns = 2 * obs_dim + 4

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

    def add(self, s, a_idx: int, r: float, ns, terminated: bool, truncated: bool):
        self.row[:OBS_DIM] = s
        self.row[OBS_DIM:2*OBS_DIM] = ns
        self.row[2*OBS_DIM:] = float(a_idx), float(r), float(terminated), float(truncated)
        self.data[self.pos].copy_(self.source)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        ids = self.rng.choice(self.size, size=batch_size, replace=False)
        indices = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        rows = self.data.index_select(0, indices)
        return (
            rows[:, :OBS_DIM],
            rows[:, 2*OBS_DIM].long(),
            rows[:, 2*OBS_DIM + 1],
            rows[:, OBS_DIM:2*OBS_DIM],
            rows[:, 2*OBS_DIM + 2],
            rows[:, 2*OBS_DIM + 3],
        )


class DiscreteDoubleDQN:
    """8/16-direction DoubleDQN with persistent exploration for discrete-vs-continuous comparison."""

    def __init__(self, cfg, seed: int, device: str = "cpu"):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.n_actions = int(cfg.discrete_dirs)
        self.dirs = direction_table(self.n_actions)
        self.online = DiscreteQNet(self.n_actions).to(self.device)
        self.target = copy.deepcopy(self.online).to(self.device)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.q_lr)
        self.updates = 0
        self.reset_exploration()

    def reset_exploration(self):
        self._left = 0
        self._random_mode = False
        self._dir_idx = 0

    def epsilon(self, step: int) -> float:
        frac = min(1.0, float(step) / float(self.cfg.decay_steps))
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    @torch.no_grad()
    def select_index(self, obs, step: int = 0, explore: bool = False) -> int:
        if not explore:
            s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online(s).argmax(dim=-1).item())
        if self._left <= 0:
            self._left = int(self.cfg.q_persistence)
            self._random_mode = bool(self.rng.random() < self.epsilon(step))
            if self._random_mode:
                self._dir_idx = int(self.rng.integers(0, self.n_actions))
        self._left -= 1
        if self._random_mode:
            return self._dir_idx
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.online(s).argmax(dim=-1).item())

    def act(self, obs, step: int = 0, explore: bool = False):
        idx = self.select_index(obs, step=step, explore=explore)
        if explore:
            return self.dirs[idx], idx
        return self.dirs[idx]

    def update(self, batch) -> float:
        s, a, r, ns, term, _ = batch
        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best_next = self.online(ns).argmax(dim=1, keepdim=True)
            next_q = self.target(ns).gather(1, best_next).squeeze(1)
            target = r + self.cfg.gamma * (1.0 - term) * next_q
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_norm)
        self.opt.step()
        self.updates += 1
        return float(loss.item())

    def sync(self):
        self.target.load_state_dict(self.online.state_dict())

    def state_dict(self):
        return {"online": self.online.state_dict(), "updates": self.updates}
