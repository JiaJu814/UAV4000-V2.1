"""Scalar world-frame simulation. Explicit reset preserves the terminal frame."""
import math
from operator import index

import numpy as np

from uav_cont.config import get_spec
from uav_cont.energy import flight_cost, initial_energy
from uav_cont.geometry import serve, trajectory

from .config import OBS_DIM, WORLD, FogConfig
from .coverage import aggregate, update_coverage
from .maps import MapRegistry, require_open, seed_range
from .metrics import EpisodeAudit
from .observation import Frame, encode, visible_nodes
from .polling import PollingState, in_lens, subpath
from .reward import StepGoal, rewards, settle


class FogEnv:
    """Use one instance per lane, sharing a MapRegistry across the job.

    reset(seed=map_id) -> (Frame, info)
    step((vx/vmax, vy/vmax)) -> (Frame, r_train, terminated, truncated, info)
    Both terminal flags stop bootstrap. Use info["r_eval"] for scoring.
    Policies consume Frame only. Enable audit solely for offline accounting.
    """

    obs_dim = OBS_DIM
    action_dim = WORLD.action_dim

    def __init__(self, config: FogConfig, *, split="train", registry=None, audit=False,
                 geometry_audit=False):
        if split == "test":
            raise PermissionError("sealed test maps require independent evaluation")
        seed_range(split)  # validate before the first reset
        self.config = config
        self.obs_dim = config.world.obs_dim
        self.sense = getattr(config, "observation", None)
        self.spec = get_spec(config.drone)
        self.split = split
        self.registry = registry if registry is not None else MapRegistry()
        self.audit = audit
        self.geometry_audit = geometry_audit
        self.done = True

    def _load_map(self, seed):
        return self.registry.load(require_open(seed, self.split), self.split)

    def reset(self, *, seed):
        seed = index(seed)
        self._targets, self._required_s = self._load_map(seed)
        self.stats = EpisodeAudit(self.geometry_audit) if self.audit else None
        self.map_seed = seed
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.discovered = np.zeros(WORLD.n, dtype=bool)
        # Unknown demands are not copied to the scheduling state before discovery.
        self.left_s = np.zeros(WORLD.n)
        self.poll = PollingState()
        self.cov400 = np.zeros((WORLD.fine, WORLD.fine), dtype=bool)
        self.cov40 = np.zeros((WORLD.grid, WORLD.grid), dtype=np.uint8)
        self.covered_cells = 0
        self.blocked = np.zeros(2)
        self.steps = 0
        self.rx_s = self.query_s = self.hover_s = 0.
        self.ep_cov_r = self.ep_nf_r = 0.
        self.remaining = initial_energy(self.spec)
        self.flight_energy_j = self.landing_energy_j = 0.
        self.done = False
        self.reason = None
        nodes = self.visible()
        return self._frame(nodes), self._info(nodes)

    @property
    def query_energy_j(self):
        return self.config.query_w * self.query_s

    @property
    def rx_energy_j(self):
        return self.config.rx_w * self.rx_s

    def visible(self):
        """Distance-ordered copies for observation, goal selection and future R6."""
        return visible_nodes(self.pos, self.discovered, self._targets, self.left_s)

    def _frame(self, nodes):
        vec = encode(self.config, self.pos, self.vel, self.remaining, self.spec,
                     self.steps, nodes, self.poll)
        if self.sense:
            from .sense import extend
            vec = extend(self.sense, vec, self.pos, self.vel, self.blocked, self.cov40,
                         self.poll, self.config.horizon-self.steps, nodes.found == WORLD.n)
        return Frame(vec, self.cov40.copy())

    def _info(self, nodes):
        takeoff = self.spec.takeoff_energy_j
        total = (takeoff + self.flight_energy_j + self.rx_energy_j
                 + self.query_energy_j + self.landing_energy_j)
        info = dict(map_seed=self.map_seed, steps=self.steps, elapsed_s=self.steps * WORLD.dt_s,
                    phase=nodes.phase, found_nodes=nodes.found,
                    collected_nodes=nodes.completed, success=self.reason == "success",
                    reason=self.reason, distance_m=self.poll.distance_m,
                    rx_s=self.rx_s, query_s=self.query_s, hover_s=self.hover_s,
                    query_pending=bool(self.poll.query_rem_s > 0.),
                    covered_cells=self.covered_cells, energy_rem_j=self.remaining,
                    takeoff_energy_j=takeoff, landing_energy_j=self.landing_energy_j,
                    rx_energy_j=self.rx_energy_j, query_energy_j=self.query_energy_j,
                    flight_energy_j=self.flight_energy_j, total_energy_j=total)
        if self.audit:
            info["audit_only"] = {"service_fraction": self.rx_s / float(self._required_s.sum())}
        return info

    def _receive(self, times, path):
        if self.audit:
            self.stats.receive(times, path, self._targets, self.config.radius_m)
        # Ascending original IDs preserve serve's secondary tie-break after slicing.
        ids = np.flatnonzero(self.discovered & (self.left_s > 0.))
        if not len(ids):
            return 0.
        left = self.left_s[ids]
        used = serve(times, path, self._targets[ids], self.config.radius_m, left)
        self.left_s[ids] = left
        return used

    def _answer(self, window):
        radius = self.config.radius_m
        fresh = in_lens(self._targets, window.q_start, window.q_end, radius) & ~self.discovered
        self.left_s[fresh] = self._required_s[fresh]
        self.discovered |= fresh
        cells, area = update_coverage(self.cov400, window.q_start, window.q_end, radius,
                                      with_area=True)
        if self.audit:
            self.stats.answer(window, self._targets, radius, fresh, self.left_s, area,
                              self.steps * WORLD.dt_s + window.end_s, self.discovered.all())
        if cells:
            self.cov40 = aggregate(self.cov400)
            self.covered_cells += cells
        if self.discovered.all():
            self.poll.next_trigger_m = math.inf
        return cells, int(fresh.sum())

    def _link(self, times, path, lengths):
        """Process service -> query -> service in chronological order."""
        window = self.poll.advance(times, path, lengths)
        if window is None:
            return self._receive(times, path), 0., False, 0, 0
        rx = 0.
        if window.start_s > 0.:
            rx = self._receive(*subpath(times, path, 0., window.start_s))
        if self.audit and window.duration > 0:
            self.stats.pause(*subpath(times, path, window.start_s, window.end_s),
                             self._targets, self.config.radius_m, self.left_s)
        if window.q_end is None:
            return rx, window.duration, False, 0, 0
        cells, found = self._answer(window)
        if window.end_s < times[-1]:
            rx += self._receive(*subpath(times, path, window.end_s, times[-1]))
        return rx, window.duration, True, cells, found

    def _check_accounting(self, rx, query, flight, energy_before):
        if not (rx >= 0. and query >= 0. and rx + query <= WORLD.dt_s + 1e-9):
            raise AssertionError("single-link time budget exceeded")
        known = self.discovered
        if self.left_s[~known].any():
            raise AssertionError("unknown node has nonzero demand in scheduler")
        served = float((self._required_s[known] - self.left_s[known]).sum())
        if not math.isclose(served, self.rx_s, abs_tol=1e-7, rel_tol=0.):
            raise AssertionError("cumulative reception time mismatch")
        spent = energy_before - self.remaining - self.landing_energy_j
        expected = flight + self.config.rx_w * rx + self.config.query_w * query
        if not math.isclose(spent, expected, abs_tol=1e-7, rel_tol=0.):
            raise AssertionError("step energy mismatch")

    def step(self, action):
        if self.done:
            raise RuntimeError("reset required before stepping")
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("expected finite world-frame velocity pair")

        initial = self.visible()
        goal = StepGoal.lock(self.pos, initial)
        energy_before = self.remaining
        times, path, velocity, wall = trajectory(
            self.pos, self.vel, action, WORLD.dt_s, WORLD.vmax, WORLD.accel)
        durations = np.diff(times)
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        speeds = lengths / durations
        flight = flight_cost(self.spec, speeds, durations)
        rx, query, answered, cells, found = self._link(times, path, lengths)
        if self.sense in ("DE0", "DE"):
            from .sense import blocked
            self.blocked = blocked(self.pos, self.vel, action, path[-1]) if wall else np.zeros(2)
        self.pos = path[-1].copy()
        self.vel = velocity
        self.steps += 1
        self.rx_s += rx
        self.query_s += query
        self.hover_s += float(durations[speeds < 1e-8].sum())
        self.flight_energy_j += flight
        cost = flight + self.config.rx_w * rx + self.config.query_w * query

        final = self.visible()
        k_done = final.completed - initial.completed
        before_land = energy_before - cost
        self.remaining, term, trunc, terminal = settle(
            before_land, self.pos, final.completed, self.steps, self.spec, self.config.horizon)
        self.landing_energy_j = before_land - self.remaining
        self.done = term or trunc
        if self.done:
            if trunc:
                self.reason = "timeout"
            elif self.landing_energy_j > 0.:
                self.reason = "success" if self.remaining >= 0. else "landing_energy"
            else:
                self.reason = "energy"
        self._check_accounting(rx, query, flight, energy_before)

        terms = rewards(self.config, goal, self.pos, k_done=k_done, step_energy_j=cost,
                        hit_wall=wall, terminal=terminal, dt_rx_s=rx,
                        query_completed=answered, new_cells=cells, new_found=found,
                        ep_cov_r=self.ep_cov_r, ep_nf_r=self.ep_nf_r)
        self.ep_cov_r += terms["coverage_bonus"]
        self.ep_nf_r += terms["discovery_bonus"]
        if self.audit:
            self.stats.record(initial.phase, goal.distance, terms, wall)
        info = self._info(final)
        info.update(terms, phase_start=initial.phase, dt_rx_s=rx, dt_query_s=query,
                    query_completed=answered, new_cells=cells, new_found=found,
                    k_done=k_done, hit_wall=wall, step_flight_j=flight, step_energy_j=cost)
        return self._frame(final), terms["r_train"], term, trunc, info
