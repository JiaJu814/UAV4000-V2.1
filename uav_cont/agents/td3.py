"""Twin Delayed Deep Deterministic Policy Gradient (TD3) for continuous 2D UAV control."""
import copy
import numpy as np
import torch
from torch.nn import functional as F
from .networks import DeterministicActor, QCritic


class TD3:
    def __init__(self, cfg, seed: int, device: str = "cpu"):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        self.actor = DeterministicActor(2).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.q1 = QCritic(2).to(self.device)
        self.q2 = QCritic(2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).to(self.device)
        self.q2_target = copy.deepcopy(self.q2).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.critic_lr
        )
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
            noise = (torch.randn_like(a) * self.cfg.policy_noise).clamp(
                -self.cfg.noise_clip, self.cfg.noise_clip
            )
            na = (self.actor_target(ns) + noise).clamp(-1.0, 1.0)
            tq = torch.min(self.q1_target(ns, na), self.q2_target(ns, na))
            target = r + self.cfg.gamma * (1.0 - term) * tq

        critic_loss = F.mse_loss(self.q1(s, a), target) + F.mse_loss(self.q2(s, a), target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), self.cfg.grad_norm)
        self.critic_opt.step()

        self.updates += 1
        if self.updates % self.cfg.policy_delay == 0:
            actor_loss = -self.q1(s, self.actor(s)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_norm)
            self.actor_opt.step()

            tau = self.cfg.tau
            with torch.no_grad():
                for net, tnet in ((self.actor, self.actor_target),
                                  (self.q1, self.q1_target),
                                  (self.q2, self.q2_target)):
                    for p, tp in zip(net.parameters(), tnet.parameters()):
                        tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        return float(critic_loss.item())

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "updates": self.updates,
        }
