"""One synchronous decision per lane. Commit the transition before any lane reset."""
import copy
from itertools import chain

import numpy as np
import torch
from torch.nn import functional as F

from .config import NetworkConfig
from .networks import Actor, Critic
from .replay_checkpoint import Replay

DEFAULT = NetworkConfig().schedule


def expected_updates(steps, algo, schedule=DEFAULT):
    if algo == "PPO":
        return (steps // schedule.rollout_size * schedule.update_epochs
                * (schedule.rollout_size // schedule.mini_batch_size))
    if algo == "SAC":
        return max(0, steps - schedule.warmup) // schedule.train_freq
    raise ValueError(algo)


def gae(rewards, values, dones, tail, gamma=.99, lam=.95):
    """[time, lanes]. A horizon failure masks both TD bootstrap and the GAE trace."""
    if (rewards.ndim != 2 or rewards.shape != values.shape or dones.shape != values.shape
            or tail.shape != values.shape[1:]):
        raise ValueError("GAE axes must be [time, lanes] with one tail value per lane")
    adv = torch.empty_like(values)
    trace = torch.zeros_like(tail)
    for t in reversed(range(len(rewards))):
        mask = (~dones[t].bool()).to(values.dtype)
        delta = rewards[t] + gamma * mask * tail - values[t]
        trace = delta + gamma * lam * mask * trace
        adv[t] = trace
        tail = values[t]
    return adv, adv + values


def _optimize(opt, loss, params, clip):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
    opt.step()


class Learner:
    def __init__(self, cfg, seed, device, lanes):
        self.device = torch.device(device)
        self.lanes = lanes
        self.cfg = cfg.network.schedule
        self.updates = 0
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.actor = Actor(cfg, self.algo).to(device)

    def tensors(self, frame):
        return tuple(x.to(self.device) for x in frame)

    def snapshot(self):
        return dict(parts={name: getattr(self, name).state_dict() for name in self.parts},
                    updates=self.updates, rng=self.rng.bit_generator.state,
                    buffer=self.buffer_state())

    def restore(self, state, steps):
        if state["updates"] != expected_updates(steps, self.algo, self.cfg):
            raise ValueError("wrong update count")
        for key in self.parts:
            getattr(self, key).load_state_dict(state["parts"][key])
        self.rng.bit_generator.state = state["rng"]
        self.updates = state["updates"]
        self.load_buffer(state["buffer"], steps)


class PPO(Learner):
    algo = "PPO"
    parts = ("actor", "critic", "opt")

    def __init__(self, cfg, seed, device="cpu", lanes=16):
        super().__init__(cfg, seed, device, lanes)
        if self.cfg.rollout_size % lanes:
            raise ValueError("unaligned rollout")
        self.critic = Critic(cfg).to(device)
        self.params = list(chain(self.actor.parameters(), self.critic.parameters()))
        self.opt = torch.optim.Adam(self.params, lr=self.cfg.ppo_lr)
        self.pending = []

    @torch.no_grad()
    def act(self, frame, steps):
        x = self.tensors(frame)
        action, logp = self.actor.sample(*x)
        return action.cpu(), (logp.cpu(), self.critic(*x).cpu())

    def observe(self, frame, action, aux, transition, steps):
        self.pending.append((*frame, action, *aux, transition.reward, transition.done))
        if len(self.pending) * self.lanes < self.cfg.rollout_size:
            return None
        with torch.no_grad():
            tail = self.critic(*self.tensors(transition.next_frame)).cpu()
        vec, cov, actions, logp, values, rewards, dones = map(torch.stack, zip(*self.pending))
        c = self.cfg
        adv, ret = gae(rewards, values, dones, tail, c.gamma, c.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        batch = [x.flatten(0, 1).to(self.device) for x in (vec, cov, actions, logp, adv, ret)]
        losses = []
        for _ in range(c.update_epochs):
            order = self.rng.permutation(c.rollout_size)
            for indices in np.split(order, c.rollout_size // c.mini_batch_size):
                idx = torch.as_tensor(indices, device=self.device, dtype=torch.long)
                losses.append(self.update(*(x[idx] for x in batch)))
        self.pending.clear()
        return dict(loss=float(np.mean(losses)), grad_ratio=self.actor.encoder.gradient_ratio(),
                    value_grad_ratio=self.critic.encoder.gradient_ratio())

    def update(self, vec, cov, action, old_logp, adv, ret):
        c = self.cfg
        dist = self.actor.dist(vec, cov)
        ratio = (dist.log_prob(action).sum(-1) - old_logp).exp()
        clipped = ratio.clamp(1 - c.clip_range, 1 + c.clip_range)
        surrogate = torch.minimum(ratio * adv, clipped * adv)
        loss = (-surrogate.mean() + c.vf_coef * F.mse_loss(self.critic(vec, cov), ret)
                - c.ent_coef * dist.entropy().sum(-1).mean())
        _optimize(self.opt, loss, self.params, c.ppo_grad_norm)
        self.updates += 1
        return loss.item()

    def buffer_state(self):
        return dict(pending=list(self.pending))

    def load_buffer(self, state, steps):
        pending = state["pending"]
        if len(pending) * self.lanes != steps % self.cfg.rollout_size:
            raise ValueError("inconsistent partial PPO rollout")
        self.pending = list(pending)


class SAC(Learner):
    algo = "SAC"
    parts = ("actor", "q1", "q2", "target1", "target2", "actor_opt", "critic_opt", "alpha_opt")

    def __init__(self, cfg, seed, device="cpu", lanes=8):
        super().__init__(cfg, seed, device, lanes)
        c = self.cfg
        self.q1 = Critic(cfg, q=True).to(device)
        self.q2 = Critic(cfg, q=True).to(device)
        self.target1 = copy.deepcopy(self.q1).requires_grad_(False)
        self.target2 = copy.deepcopy(self.q2).requires_grad_(False)
        self.q_params = list(chain(self.q1.parameters(), self.q2.parameters()))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.actor_lr)
        self.critic_opt = torch.optim.Adam(self.q_params, lr=c.critic_lr)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=c.alpha_lr)
        self.replay = Replay(seed, c.buffer_size)

    @torch.no_grad()
    def act(self, frame, steps):
        n = self.lanes
        warm = min(n, max(0, self.cfg.warmup - steps))
        actions = torch.empty((n, 2))
        if warm:
            actions[:warm] = torch.as_tensor(self.rng.uniform(-1, 1, (warm, 2)))
        if warm < n:
            x = self.tensors(tuple(t[warm:] for t in frame))
            actions[warm:] = self.actor.sample(*x)[0].cpu()
        return actions, None

    def observe(self, frame, action, aux, transition, steps):
        self.replay.add(frame, transition.next_frame, action, transition.reward,
                        transition.done, transition.truncated)
        due = expected_updates(steps + self.lanes, self.algo, self.cfg) - self.updates
        if not due:
            return None
        losses = [self.update(*self.replay.sample(self.cfg.batch_size, self.device))
                  for _ in range(due)]
        critic, actor = np.mean(losses, axis=0)
        return dict(loss=float(critic), actor_loss=float(actor), alpha=self.log_alpha.exp().item(),
                    grad_ratio=self.actor.encoder.gradient_ratio(),
                    q1_grad_ratio=self.q1.encoder.gradient_ratio(),
                    q2_grad_ratio=self.q2.encoder.gradient_ratio())

    def update(self, frame, next_frame, actions, reward, done, truncated):
        c = self.cfg
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            na, logp = self.actor.sample(*next_frame)
            tq = torch.minimum(self.target1(*next_frame, na), self.target2(*next_frame, na))
            terminal = done.bool() | truncated.bool()
            target = reward + c.gamma * (tq - alpha * logp).masked_fill(terminal, 0.)
        critic = (F.mse_loss(self.q1(*frame, actions), target)
                  + F.mse_loss(self.q2(*frame, actions), target))
        _optimize(self.critic_opt, critic, self.q_params, c.grad_norm)

        self.q1.requires_grad_(False)
        self.q2.requires_grad_(False)
        try:
            pi, logp = self.actor.sample(*frame)
            q = torch.minimum(self.q1(*frame, pi), self.q2(*frame, pi))
            actor = (alpha * logp - q).mean()
            _optimize(self.actor_opt, actor, self.actor.parameters(), c.grad_norm)
        finally:
            self.q1.requires_grad_(True)
            self.q2.requires_grad_(True)
        temperature = -(self.log_alpha * (logp.detach() - 2.)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        temperature.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for net, target_net in ((self.q1, self.target1), (self.q2, self.target2)):
                for p, t in zip(net.parameters(), target_net.parameters()):
                    t.lerp_(p, c.tau)
        self.updates += 1
        return critic.item(), actor.item()

    def buffer_state(self):
        return dict(replay=self.replay.snapshot(), log_alpha=self.log_alpha.detach().cpu().clone())

    def load_buffer(self, state, steps):
        self.replay.restore(state["replay"])
        if (self.replay.size != min(steps, self.replay.capacity)
                or self.replay.pos != steps % self.replay.capacity):
            raise ValueError("inconsistent SAC ring position")
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
