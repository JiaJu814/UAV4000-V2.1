import torch
from torch.distributions import Categorical
from .networks import Actor, Critic

class PPO:
    def __init__(self, cfg, seed, device='cpu'):
        self.cfg = cfg
        self.device = device
        torch.manual_seed(seed)
        self.actor = Actor().to(device)
        self.critic = Critic().to(device)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params, lr=cfg.ppo_lr)

    @torch.no_grad()
    def sample(self, obs, explore=True):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.actor(obs_t)
        dist = Categorical(logits=logits)
        if explore:
            action = dist.sample().item()
        else:
            action = torch.argmax(logits, dim=-1).item()
        value = self.critic(obs_t).item()
        logp = dist.log_prob(torch.tensor(action, device=self.device)).item()
        return action, value, logp

    def act(self, obs, explore=False):
        if explore:
            return self.sample(obs, True)[0]
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.actor(obs_t).argmax(dim=-1).item())

    def act_batch(self, observations):
        from .inference import greedy_batch
        return greedy_batch(self.actor, observations, self.device, self.act)

    @torch.no_grad()
    def value(self, obs):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.critic(obs_t).item()


    def update(self, rows):
        from .rollout import finish
        obs, actions, old_logp, adv, returns = (
            torch.as_tensor(v, device=self.device, dtype=torch.long if i == 1 else torch.float32)
            for i, v in enumerate(finish(rows, self.cfg))
        )
        last_loss = 0.0
        for _ in range(self.cfg.update_epochs):
            perm = torch.randperm(obs.size(0))
            for start in range(0, obs.size(0), self.cfg.mini_batch_size):
                idx = perm[start:start + self.cfg.mini_batch_size]
                mb_obs = obs[idx]
                mb_actions = actions[idx]
                mb_old_logp = old_logp[idx]
                mb_adv = adv[idx]
                mb_returns = returns[idx]

                logits = self.actor(mb_obs)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(mb_actions)
                entropy = dist.entropy()

                ratio = torch.exp(new_logp - mb_old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_range, 1.0 + self.cfg.clip_range) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                values = self.critic(mb_obs).squeeze(-1)
                value_loss = torch.nn.functional.mse_loss(values, mb_returns)

                loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy.mean()

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, self.cfg.ppo_grad_norm)
                self.opt.step()

                last_loss = loss.item()
        return last_loss
