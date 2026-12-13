import copy
import numpy as np
import torch
import torch.nn as nn
from .networks import QNet


class DQN:
    def __init__(self, cfg, seed, device='cpu', net=QNet):
        self.cfg = cfg
        self.device = device
        torch.manual_seed(seed)
        self.online = net().to(device)
        self.target = copy.deepcopy(self.online)
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.q_lr)
        self.rng = np.random.default_rng(seed)

    def sync(self):
        self.target.load_state_dict(self.online.state_dict())

    def act(self, obs, explore=False, step=0):
        if explore:
            eps = max(self.cfg.epsilon_end,
                      self.cfg.epsilon_start - (self.cfg.epsilon_start - self.cfg.epsilon_end) * step / self.cfg.decay_steps)
            if self.rng.random() < eps:
                return int(self.rng.integers(0, 4))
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
