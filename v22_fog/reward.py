"""Only step-start visible geometry, public events and actual energy enter rewards."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from uav_cont.terminal import settle as _settle
from uav_cont.config import MAX_STEPS
from .config import WORLD, REWARDS


@dataclass(frozen=True)
class StepGoal:
    target: Optional[np.ndarray]
    distance: float
    collecting: bool = False

    @classmethod
    def lock(cls, pos, nodes):
        goal = nodes.goal
        if goal is None:
            return cls(None, 0.)
        return cls(goal.copy(), float(np.hypot(*(goal - pos))), nodes.phase == "collect")

    def shaping(self, pos):
        if self.target is None:
            return 0.
        distance = float(np.hypot(*(self.target - pos)))
        return REWARDS.shaping * (self.distance - distance) / REWARDS.unit_m


def settle(remaining, pos, completed, steps, spec, horizon=600):
    """F07: the old terminal function needs only whether anything is outstanding."""
    # A hidden node is outstanding even when there is no visible active node.
    # Legacy steps is used solely for its last predicate, after landing and energy.
    clock = MAX_STEPS if steps >= horizon else 0
    return _settle(remaining, pos, [completed != WORLD.n], clock, spec)


def exploration_bonus(cfg, query_completed, new_cells, new_found, ep_cov_r, ep_nf_r):
    if not query_completed or not cfg.use_explore_bonus:
        return 0., 0.
    r = cfg.rewards
    return (min(max(0., r.coverage - ep_cov_r), r.coverage * new_cells / WORLD.fine**2),
            min(max(0., r.discovery_cap - ep_nf_r), r.discovery * new_found))


def rewards(cfg, goal, pos, *, k_done, step_energy_j, hit_wall, terminal,
            dt_rx_s, query_completed, new_cells, new_found, ep_cov_r, ep_nf_r):
    r = cfg.rewards
    shaping = goal.shaping(pos)
    cov, nf = exploration_bonus(cfg, query_completed, new_cells, new_found, ep_cov_r, ep_nf_r)
    r_eval = (r.collect * k_done - r.energy * step_energy_j
              + r.eval_shaping * shaping + r.wall * float(hit_wall) + terminal)
    r_train = (r.eval_scale * r_eval + r.train_shaping * shaping
               + r.rx_per_s * dt_rx_s + r.step + cov + nf)
    if getattr(cfg, "arm", None) == "B" and goal.collecting:
        end = float(np.hypot(*(goal.target - pos)))
        gap = max(0., goal.distance - cfg.radius_m) - max(0., end - cfg.radius_m)
        # Replace the entire training contribution, including the scaled evaluation term.
        weight = r.train_shaping + r.eval_scale * r.eval_shaping
        r_train += weight * (r.shaping * gap / r.unit_m - shaping)
    return dict(r_eval=r_eval, r_train=r_train, shaping=shaping, terminal=terminal,
                coverage_bonus=cov, discovery_bonus=nf)
