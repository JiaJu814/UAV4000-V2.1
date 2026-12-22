"""Batch adapters. The loss functions and optimizers live in uav_cont.agents."""
import numpy as np
import torch

from uav_cont.agents import ContinuousPPO, SAC
from uav_cont.agents.replay_cont import ContinuousReplay


class BatchedPPO(ContinuousPPO):
    def _gae(self, rewards, values, dones, last_value):
        # Keep time and lane axes separate until after advantage calculation.
        result = [super(BatchedPPO, self)._gae(rewards[:, j], values[:, j],
                                             dones[:, j], last_value[j])
                  for j in range(rewards.shape[1])]
        return tuple(np.stack(items, axis=1).reshape(-1) for items in zip(*result))


class PPOCollector:
    components = ("actor", "critic", "opt")

    def __init__(self, cfg, seed, device, lanes):
        if cfg.rollout_size % lanes:
            raise ValueError("PPO rollout must be divisible by lane count")
        self.agent = BatchedPPO(cfg, seed, device)
        self.agent.actor.log_std.data.fill_(-1.2)  # V2.1 FrameDense
        self.horizon = cfg.rollout_size // lanes
        self.pending = []

    def tick(self, flights, steps):
        agent = self.agent
        with torch.no_grad():
            x = torch.as_tensor(flights.obs, device=agent.device)
            dist = agent.actor.dist(x)
            actions = dist.sample()
            logp = dist.log_prob(actions).sum(-1)
            values = agent.critic(x).squeeze(-1)
        # Keep the unclipped Gaussian sample for PPO, as in the serial runner.
        t = flights.step(actions.cpu().numpy())
        self.pending.append((x, actions, logp, values, t.reward, t.done))
        if len(self.pending) < self.horizon:
            return None
        with torch.no_grad():
            tail = agent.critic(torch.as_tensor(flights.obs, device=agent.device))
            last = tail.squeeze(-1).cpu().numpy()
        states, acts, logs, vals, rewards, dones = zip(*self.pending)
        rollout = (torch.cat(states), torch.cat(acts), torch.cat(logs),
                   np.stack(rewards), torch.stack(vals).cpu().numpy(), np.stack(dones))
        loss = agent.update(rollout, last)
        self.pending.clear()
        return loss

    def buffer_state(self):
        return {"pending": self.pending}

    def load_buffer(self, state):
        self.pending = [tuple(x.to(self.agent.device) for x in row[:4]) + tuple(row[4:])
                        for row in state["pending"]]


class BatchReplay(ContinuousReplay):
    """Same row layout and without-replacement sampler as V2.1."""

    def add_batch(self, states, actions, transition):
        n = len(states)
        if not 0 < n <= self.capacity:
            raise ValueError("Invalid replay batch size")
        rows = np.concatenate((states, transition.next_obs, actions,
                               transition.reward[:, None], transition.done[:, None],
                               transition.truncated[:, None]), axis=1)
        if rows.shape != (n, self.columns):
            raise ValueError("Replay width mismatch")
        batch = torch.as_tensor(rows, dtype=self.data.dtype, device=self.device)
        first = min(n, self.capacity - self.pos)
        self.data[self.pos:self.pos + first].copy_(batch[:first])
        if first < n:
            self.data[:n - first].copy_(batch[first:])
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)


def updates_due(before, after, cfg):
    # Count eligible global step numbers, including a tick that crosses warmup.
    return (max(after, cfg.warmup) // cfg.train_freq
            - max(before, cfg.warmup) // cfg.train_freq)


class SACCollector:
    components = ("actor", "q1", "q2", "q1_target", "q2_target",
                  "actor_opt", "critic_opt", "alpha_opt")

    def __init__(self, cfg, seed, device, lanes):
        self.agent = SAC(cfg, seed, device)
        self.replay = BatchReplay(cfg.buffer_size, seed, device)
        self.random = np.random.default_rng(seed)

    def tick(self, flights, steps):
        agent, cfg = self.agent, self.agent.cfg
        states = flights.obs
        n = len(states)
        warm = min(n, max(0, cfg.warmup - steps))
        actions = np.empty((n, 2), dtype=np.float32)
        if warm:
            actions[:warm] = self.random.uniform(-1, 1, size=(warm, 2))
        if warm < n:
            with torch.no_grad():
                x = torch.as_tensor(states[warm:], device=agent.device)
                actions[warm:] = agent.actor.sample(x)[0].cpu().numpy()
        t = flights.step(actions)
        self.replay.add_batch(states, actions, t)
        losses = [agent.update(self.replay.sample(cfg.batch_size))
                  for _ in range(updates_due(steps, steps + n, cfg))]
        self.last_losses = losses  # scalars for reporting only, no graph or replay state
        return sum(losses) / len(losses) if losses else None

    def buffer_state(self):
        r = self.replay
        # A view into the 100k backing storage would serialize unused slots.
        data = r.data if r.size == r.capacity else r.data[:r.size].clone()
        return dict(data=data, size=r.size, pos=r.pos, rng=r.rng.bit_generator.state,
                    warm_rng=self.random.bit_generator.state,
                    log_alpha=self.agent.log_alpha.detach())

    def load_buffer(self, state):
        r = self.replay
        r.size, r.pos = state["size"], state["pos"]
        if not (0 <= r.size <= r.capacity and 0 <= r.pos < r.capacity):
            raise ValueError("Invalid replay cursor")
        r.data[:r.size].copy_(state["data"])
        r.rng.bit_generator.state = state["rng"]
        self.random.bit_generator.state = state["warm_rng"]
        with torch.no_grad():
            self.agent.log_alpha.copy_(state["log_alpha"])
