"""Vanilla DDPG (single Critic, no policy delay or target smoothing) as weak continuous baseline."""
import copy
import numpy as np
import torch
from torch.nn import functional as F
from .networks import DeterministicActor, QCritic


class DDPG:
    def __init__(self, cfg, seed: int, device: str = "cpu"):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        self.actor = DeterministicActor(2).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic = QCritic(2).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, explore: bool = False) -> np.ndarray:
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.actor(s).squeeze(0).cpu().numpy()
        if explore:
            a = a + self.rng.normal(0.0, self.cfg.expl_noise, size=2)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def update(self, batch) -> float:
        s, a, r, ns, term, _ = batch
        with torch.no_grad():
            na = self.actor_target(ns)
            target = r + self.cfg.gamma * (1.0 - term) * self.critic_target(ns, na)

        critic_loss = F.mse_loss(self.critic(s, a), target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_norm)
        self.critic_opt.step()

        actor_loss = -self.critic(s, self.actor(s)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_norm)
        self.actor_opt.step()

        tau = self.cfg.tau
        with torch.no_grad():
            for net, tnet in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
                for p, tp in zip(net.parameters(), tnet.parameters()):
                    tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        self.updates += 1
        return float(critic_loss.item())

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "updates": self.updates,
        }
