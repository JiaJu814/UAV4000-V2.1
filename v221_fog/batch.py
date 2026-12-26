"""Versioned batch bridge. No changes to the V2.2 checkpoint reader."""
from copy import deepcopy
from dataclasses import fields
import math
import numpy as np
import torch
from v22_fog.batch import FlightBatch, PollingState
from v22_fog.config import WORLD
from .opportunity import Opportunity

BASE = {f.name for f in fields(PollingState)}
EXTRA = {f.name for f in fields(Opportunity)} - BASE


def validate(p):
    k, n = p.opportunities, p.skipped
    if (type(k) is not int or type(n) is not int or not 0 <= n <= k
            or p.pending is not None or (p.used is not None and type(p.used) is not bool)
            or not 0 <= p.query_rem_s <= WORLD.window_s
            or not math.isfinite(p.distance_m) or p.distance_m < 0
            or (p.q_start is None) != (p.query_rem_s == 0)
            or (p.q_start is not None and (np.shape(p.q_start) != (2,) or
                                          not np.isfinite(p.q_start).all()))
            or (p.used is False and (n == 0 or p.query_rem_s))
            or (p.used is True and n == k)):
        raise ValueError("inconsistent D03 decision or handshake")
    if p.next_trigger_m != math.inf and (
            p.next_trigger_m != (k+1)*WORLD.interval_m or
            not k*WORLD.interval_m-1e-8 <= p.distance_m < p.next_trigger_m):
        raise ValueError("inconsistent D03 opportunity cursor")


class ChoiceBatch(FlightBatch):
    def __init__(self, cfg, seed, lanes):
        super().__init__(cfg, seed, lanes)
        for env in self.envs:
            env.poll = Opportunity()

    def tick(self, learner, steps):
        velocity, ask, prob, motion_lp, query_lp, value = learner.decide(self.frame)
        for env, bit in zip(self.envs, ask.tolist()):
            env.poll.choose(bit)
        tr = self.step(velocity)
        active = torch.tensor([e.poll.used is not None for e in self.envs])
        mask = active & (learner.mode == "learned")
        packed = torch.cat([velocity, ask[:, None].float(), mask[:, None].float()], 1)
        aux = (motion_lp + mask*query_lp, value)
        loss = learner.observe(self.frame, packed, aux, tr._replace(episodes=[]), steps)
        self.frame = tr.next_frame
        for row in tr.episodes:
            p = self.envs[row["lane"]].poll
            row.update(opportunities=p.opportunities, skipped=p.skipped)
        if tr.episodes:
            self.frame = tuple(x.clone() for x in tr.next_frame)
            for lane, seed in self.pool.assign(r["lane"] for r in tr.episodes).items():
                env = self.envs[lane]
                frame, _ = env.reset(seed=seed)
                env.poll = Opportunity()
                for dst, src in zip(self.frame, frame):
                    dst[lane].copy_(torch.from_numpy(src))
        return loss, tr.episodes, dict(action=packed, opportunity=active,
                                      probability=prob, logp=aux[0], reward=tr.reward)

    def snapshot(self):
        for env in self.envs:
            validate(env.poll)
        return deepcopy(super().snapshot())

    def restore(self, state):
        state = deepcopy(state)
        extra = []
        for lane in state["lanes"]:
            poll = lane["poll"]
            if set(poll) != BASE | EXTRA or lane["seed"] not in state["manifest"]:
                raise ValueError("missing D03 fields or map")
            extra.append({k: poll.pop(k) for k in EXTRA})
        super().restore(state)
        for env, attrs in zip(self.envs, extra):
            env.poll = Opportunity(**vars(env.poll), **attrs)
            validate(env.poll)
