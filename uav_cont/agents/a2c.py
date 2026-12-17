"""Continuous A2C (single-epoch unclipped Actor-Critic) as weak on-policy baseline vs PPO."""
import numpy as np
import torch
from torch.nn import functional as F
from .ppo_cont import ContinuousPPO


class ContinuousA2C(ContinuousPPO):
    """Shares GaussianActor/ValueCritic with PPO, but performs 1 unclipped gradient step per rollout."""

    def update(self, rollout, last_value: float) -> float:
        states, actions, _, rewards, values, dones = rollout
        adv, returns = self._gae(rewards, values, dones, last_value)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        s_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        dist = self.actor.dist(s_t)
        logp = dist.log_prob(a_t).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()
        policy_loss = -(logp * adv_t).mean()
        value_loss = F.mse_loss(self.critic(s_t).squeeze(-1), ret_t)
        loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy

        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            self.cfg.ppo_grad_norm,
        )
        self.opt.step()
        self.updates += 1
        return float(loss.item())
