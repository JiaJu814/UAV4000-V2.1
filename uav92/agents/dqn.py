import copy
import numpy as np
import torch
import torch.nn as nn
from .networks import QNet
from ..config import GRID_SIZE


class DQN:
    def __init__(self, cfg, seed, device='cpu', net=QNet, persistence=8):
        self.cfg = cfg
        self.device = device
        torch.manual_seed(seed)
        self.online = net().to(device)
        self.target = copy.deepcopy(self.online)
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.q_lr)
        self.rng = np.random.default_rng(seed)

        if persistence < 1:
            raise ValueError('persistence must be positive')
        self.persistence = persistence
        self.stats = dict(random_steps=0, greedy_steps=0, random_blocks=0,
                          greedy_blocks=0, boundary_resamples=0)
        self.reset_exploration()

    def reset_exploration(self):
        self.left = 0
        self.random_mode = False
        self.direction = None

    def _valid(self, obs):
        x, y = np.rint(np.asarray(obs[:2]) * (GRID_SIZE - 1)).astype(int)
        return np.array([a for a, ok in enumerate((x < GRID_SIZE-1, y > 0,
                         x > 0, y < GRID_SIZE-1)) if ok], dtype=np.int64)

    def sync(self):
        self.target.load_state_dict(self.online.state_dict())

    def act(self, obs, explore=False, step=0):
        if not explore:
            # Evaluation never changes the pending training exploration block.
            return self._greedy_action(obs)
        if self.left == 0:
            epsilon = max(self.cfg.epsilon_end, self.cfg.epsilon_start -
                          (self.cfg.epsilon_start-self.cfg.epsilon_end) * step / self.cfg.decay_steps)
            self.random_mode = self.rng.random() < epsilon
            self.left = self.persistence
            if self.random_mode:
                self.direction = int(self.rng.choice(self._valid(obs)))
                self.stats['random_blocks'] += 1
            else:
                self.stats['greedy_blocks'] += 1
        self.left -= 1
        if self.random_mode:
            valid = self._valid(obs)
            if self.direction not in valid:
                self.direction = int(self.rng.choice(valid))
                self.stats['boundary_resamples'] += 1
            self.stats['random_steps'] += 1
            return self.direction
        self.stats['greedy_steps'] += 1
        return self._greedy_action(obs)

    def _greedy_action(self, obs):
        with torch.no_grad():
            q = self.online(torch.tensor(obs, dtype=torch.float32, device=self.device))
            return int(torch.argmax(q).item())


    def next_value(self, ns):
        return self.target(ns).amax(dim=1)

    def act_batch(self, observations):
        from .inference import greedy_batch
        return greedy_batch(self.online, observations, self.device, self.act)

    def update(self, batch):
        s, a, r, ns, terminated, _ = (
            torch.as_tensor(v, dtype=torch.long if i == 1 else torch.float32, device=self.device)
            for i, v in enumerate(batch)
        )
        with torch.no_grad():
            target = r + self.cfg.gamma * (1 - terminated) * self.next_value(ns)
        pred = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(pred, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.q_grad_norm)
        self.opt.step()
        return loss.item()
