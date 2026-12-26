"""Policy boundary: raw vector plus coverage counts. No access to total demand."""
from typing import NamedTuple
import math

import numpy as np

from uav_cont.energy import return_cost
from .config import OBS_DIM, WORLD


class Frame(NamedTuple):
    vec: np.ndarray
    cov40: np.ndarray


class VisibleNodes(NamedTuple):
    ids: np.ndarray
    xy: np.ndarray
    left_s: np.ndarray
    found: int

    @property
    def completed(self):
        return self.found - len(self.ids)

    @property
    def phase(self):
        if len(self.ids):
            return "collect"
        return "return" if self.found == WORLD.n else "explore"

    @property
    def goal(self):
        if len(self.ids):
            return self.xy[0]
        return np.zeros(2) if self.found == WORLD.n else None


def visible_nodes(pos, discovered, xy, left_s):
    """Take a copy of only the active rows. Stable distance ties keep ascending ID."""
    ids = np.flatnonzero(discovered)
    found = len(ids)
    active = ids[left_s[ids] > 0.]
    delta = xy[active] - pos
    order = np.argsort(np.hypot(delta[:, 0], delta[:, 1]), kind="stable")
    active = active[order]
    return VisibleNodes(active, xy[active], left_s[active], found)


def encode(cfg, pos, vel, remaining, spec, steps, nodes, poll):
    out = np.zeros(OBS_DIM, dtype=np.float32)
    out[:2] = pos / WORLD.span_m
    out[2] = max(0., remaining / spec.task_available_energy_j)
    out[3] = return_cost(spec, pos) / spec.task_available_energy_j
    n = len(nodes.ids)
    out[4:4+2*n] = ((nodes.xy - pos) / WORLD.span_m).ravel()
    out[44:44+n] = nodes.left_s / WORLD.service_s[1]
    u = vel / WORLD.vmax
    out[66:68] = u
    goal = nodes.goal
    if goal is not None:  # leave all nine goal columns zero in exploration
        delta = goal - pos
        d = float(np.hypot(*delta))
        h = delta / d if d else np.zeros(2)
        radius = cfg.radius_m if n else WORLD.landing_m
        unit = cfg.rewards.unit_m
        out[64:66] = h
        out[68:70] = delta / (d + unit)
        out[70] = unit / (d + unit)
        out[71] = d <= radius
        out[72] = h @ u
        out[73] = h[0]*u[1] - h[1]*u[0]
        out[75] = radius / (radius + d)
    out[74] = 1. - steps / cfg.horizon
    out[76] = nodes.found / WORLD.n
    out[77] = nodes.completed / WORLD.n
    if nodes.found < WORLD.n:
        out[78] = (poll.next_trigger_m - poll.distance_m) / WORLD.interval_m
    if poll.query_rem_s > 0:
        out[79] = poll.query_rem_s / WORLD.window_s
        out[83:85] = (poll.q_start - pos) / (WORLD.vmax * WORLD.window_s)
    phase = nodes.phase
    out[80:83] = (phase == "explore", phase == "collect", phase == "return")
    return out


def mlp_input(vec):
    """Call once at forward time on raw torch frames. Never scale replay in place."""
    if vec.shape[-1] not in (OBS_DIM, 99):
        raise ValueError("expected 85 or 99 columns")
    out = vec.clone()
    out[..., 4:64] *= 1. / math.sqrt(WORLD.n)
    return out
