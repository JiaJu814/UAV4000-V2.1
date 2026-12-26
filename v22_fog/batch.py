"""Synchronous CPU lanes, explicit commit-before-reset boundary."""
from collections import Counter
import math
from typing import NamedTuple

import numpy as np
import torch

from .coverage import aggregate
from .fog_env import FogEnv
from .maps import MapRegistry, TrainingPool, require_open, seed_range
from .polling import PollingState


def stack_frames(frames):
    return tuple(torch.from_numpy(np.stack(column)) for column in zip(*frames))


class Transition(NamedTuple):
    next_frame: tuple
    reward: torch.Tensor
    done: torch.Tensor
    truncated: torch.Tensor
    episodes: list


_FIELDS = ("pos", "vel", "discovered", "left_s", "steps", "remaining", "rx_s",
           "query_s", "hover_s", "flight_energy_j", "landing_energy_j", "done",
           "reason", "ep_cov_r", "ep_nf_r", "covered_cells")


def snapshot_env(env):
    poll = vars(env.poll).copy()
    poll["q_start"] = None if env.poll.q_start is None else env.poll.q_start.tolist()
    if math.isinf(poll["next_trigger_m"]):
        poll["next_trigger_m"] = None
    return dict(seed=env.map_seed, poll=poll, blocked=env.blocked.copy(), fields={k: getattr(env, k) for k in _FIELDS},
                cov400=np.packbits(env.cov400), stats=vars(env.stats).copy())


def restore_env(env, state):
    # Seed + checked map hashes recover the immutable coordinates and demands.
    env.reset(seed=state["seed"])
    for key in _FIELDS:
        setattr(env, key, state["fields"][key])
    if env.sense:
        env.blocked = np.array(state["blocked"], dtype=float)
    poll = state["poll"].copy()
    if poll["q_start"] is not None:
        poll["q_start"] = np.asarray(poll["q_start"], dtype=float)
    if poll["next_trigger_m"] is None:
        poll["next_trigger_m"] = math.inf
    env.poll = PollingState(**poll)
    if ((env.poll.q_start is None) != (env.poll.query_rem_s == 0.)
            or math.isinf(env.poll.next_trigger_m) != env.discovered.all()):
        raise ValueError("inconsistent polling state")
    env.cov400 = np.unpackbits(state["cov400"]).reshape(400, 400).astype(bool)
    env.cov40 = aggregate(env.cov400)
    if int(env.cov40.sum()) != env.covered_cells or env.done:
        raise ValueError("expected active lane with consistent coverage")
    vars(env.stats).update(state["stats"])
    return env._frame(env.visible())


class FlightBatch:
    def __init__(self, cfg, seed, lanes):
        self.pool = TrainingPool(seed)
        self.registry = MapRegistry()
        self.envs = [FogEnv(cfg, registry=self.registry, audit=True) for _ in range(lanes)]
        initial = self.pool.assign(range(lanes))
        self.frame = stack_frames([e.reset(seed=initial[i])[0] for i, e in enumerate(self.envs)])

    def step(self, actions):
        if actions.shape != (len(self.envs), 2) or not torch.isfinite(actions).all():
            raise ValueError("invalid world-frame actions")
        frames, rewards, dones, truncs, rows = [], [], [], [], []
        for lane, (env, action) in enumerate(zip(self.envs, actions.numpy())):
            frame, reward, term, trunc, info = env.step(action)
            frames.append(frame)
            rewards.append(reward)
            dones.append(bool(term or trunc))
            truncs.append(bool(trunc))
            if dones[-1]:
                rows.append(dict(env.stats.finish(info), lane=lane,
                                 map_hashes=env.registry.manifest[env.map_seed]._asdict()))
        return Transition(stack_frames(frames), torch.tensor(rewards, dtype=torch.float32),
                          torch.tensor(dones), torch.tensor(truncs), rows)

    def tick(self, learner, steps):
        actions, aux = learner.act(self.frame, steps)
        t = self.step(actions)
        # Episode summaries include audit-only demand fractions. Keep them out
        # of the optimizer interface as well as out of the policy input.
        loss = learner.observe(self.frame, actions, aux, t._replace(episodes=[]), steps)
        # Never patch t.next_frame (a learner or audit may still hold a reference).
        self.frame = t.next_frame
        if t.episodes:
            self.frame = tuple(x.clone() for x in t.next_frame)
            for lane, seed in self.pool.assign(row["lane"] for row in t.episodes).items():
                frame, _ = self.envs[lane].reset(seed=seed)
                for target, source in zip(self.frame, frame):
                    target[lane].copy_(torch.from_numpy(source))
        return loss, t.episodes

    def snapshot(self):
        p = self.pool
        return dict(lanes=[snapshot_env(e) for e in self.envs],
                    global_ep_idx=p.global_ep_idx, exposure=dict(p.exposure),
                    pool_rng=p.pool_rng.bit_generator.state, perm=p.perm,
                    manifest={k: tuple(v) for k, v in self.registry.manifest.items()})

    def restore(self, state):
        p = self.pool
        if len(state["lanes"]) != len(self.envs) or not np.array_equal(p.perm, state["perm"]):
            raise ValueError("changed lanes or training pool")
        p.global_ep_idx = state["global_ep_idx"]
        p.exposure = Counter(state["exposure"])
        if (p.global_ep_idx < len(self.envs) or p.exposure != Counter(
                int(p.perm[i % len(p.perm)]) for i in range(p.global_ep_idx))):
            raise ValueError("exposure/cursor mismatch")
        p.pool_rng.bit_generator.state = state["pool_rng"]
        for seed, hashes in state["manifest"].items():
            split = "dev" if seed in seed_range("dev") else "train"
            self.registry.load(require_open(seed, split), split)
            if tuple(self.registry.manifest[seed]) != hashes:
                raise ValueError("map generation changed")
        self.frame = stack_frames([restore_env(e, lane)
                                   for e, lane in zip(self.envs, state["lanes"])])
