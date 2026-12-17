"""Soft Actor-Critic (SAC) with automatic entropy temperature tuning and twin Q critics."""
import copy
import numpy as np
import torch
from torch.nn import functional as F
from .networks import SquashedGaussianActor, QCritic


class SAC:
    def __init__(self, cfg, seed: int, device: str = "cpu"):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        self.actor = SquashedGaussianActor(2).to(self.device)
        self.q1 = QCritic(2).to(self.device)
        self.q2 = QCritic(2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).to(self.device)
        self.q2_target = copy.deepcopy(self.q2).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.critic_lr
        )
        self.target_entropy = -2.0
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, explore: bool = False) -> np.ndarray:
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        sample_a, _, det_a = self.actor.sample(s)
        a = sample_a if explore else det_a
        return a.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, batch) -> float:
        s, a, r, ns, term, _ = batch
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            na, nlogp, _ = self.actor.sample(ns)
            tq = torch.min(self.q1_target(ns, na), self.q2_target(ns, na)) - alpha * nlogp
            target = r + self.cfg.gamma * (1.0 - term) * tq

        q1_loss = F.mse_loss(self.q1(s, a), target)
        q2_loss = F.mse_loss(self.q2(s, a), target)
        critic_loss = q1_loss + q2_loss
        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), self.cfg.grad_norm)
        self.critic_opt.step()

        pi_a, logp, _ = self.actor.sample(s)
        q_pi = torch.min(self.q1(s, pi_a), self.q2(s, pi_a))
        actor_loss = (alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_norm)
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        tau = self.cfg.tau
        with torch.no_grad():
            for p, tp in zip(self.q1.parameters(), self.q1_target.parameters()):
                tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
            for p, tp in zip(self.q2.parameters(), self.q2_target.parameters()):
                tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        self.updates += 1
        return float(critic_loss.item())

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "updates": self.updates,
        }
