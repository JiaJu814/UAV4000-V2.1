"""Continuous PPO (diagonal Gaussian actor + GAE + clipped surrogate objective)."""
import numpy as np
import torch
from torch.nn import functional as F
from .networks import GaussianActor, ValueCritic


class ContinuousPPO:
    def __init__(self, cfg, seed: int, device: str = "cpu"):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.actor = GaussianActor(2).to(self.device)
        self.critic = ValueCritic().to(self.device)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=cfg.ppo_lr
        )
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, explore: bool = False):
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.actor.dist(s)
        if not explore:
            return dist.mean.squeeze(0).cpu().numpy().astype(np.float32)
        action = dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        val = self.critic(s).squeeze(-1)
        return (
            # Store the Gaussian draw paired with logp. Only the environment clips it.
            action.squeeze(0).cpu().numpy().astype(np.float32),
            float(logp.item()),
            float(val.item()),
        )

    @torch.no_grad()
    def value(self, obs) -> float:
        s = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.critic(s).item())

    def _gae(self, rewards, values, dones, last_value):
        n = len(rewards)
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_val = last_value if t == n - 1 else values[t + 1]
            mask = 1.0 - float(dones[t])
            delta = rewards[t] + self.cfg.gamma * next_val * mask - values[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * last_gae
            adv[t] = last_gae
        returns = adv + values
        return adv, returns

    def update(self, rollout, last_value: float) -> float:
        states, actions, old_logp, rewards, values, dones = rollout
        adv, returns = self._gae(rewards, values, dones, last_value)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        s_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        olp_t = torch.as_tensor(old_logp, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        n = len(states)
        total_loss = 0.0
        count = 0
        for _ in range(self.cfg.update_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.cfg.mini_batch_size):
                idx = perm[start:start + self.cfg.mini_batch_size]
                dist = self.actor.dist(s_t[idx])
                logp = dist.log_prob(a_t[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                ratio = (logp - olp_t[idx]).exp()
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_range, 1.0 + self.cfg.clip_range) * adv_t[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(self.critic(s_t[idx]).squeeze(-1), ret_t[idx])
                loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.cfg.ppo_grad_norm,
                )
                self.opt.step()
                total_loss += float(loss.item())
                count += 1
                self.updates += 1
        return total_loss / max(1, count)

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "updates": self.updates,
        }
