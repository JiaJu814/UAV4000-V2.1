"""Single-UAV 2D continuous-motion environment (Step 1), mirroring uav92.uav_env.UAVEnv."""
import numpy as np
from .config import get_spec, RADII, N_TARGETS, MAP_SPAN_M, DT_S, V_MAX_MS, A_MAX_MS2
from .maps import make_map, TRAIN_SEEDS
from .energy import initial_energy, flight_power_w, step_cost
from .geometry import move, hits
from .observation import encode
from .terminal import settle
from .reward import reward_terms


class UAVContEnv:
    """2D continuous UAV data collection environment with (vx, vy) velocity control.

    Structured so Step 2 (multi-UAV + fog-of-war) and Step 3 (moving targets) can extend
    state/step cleanly without breaking Step 1 contracts.
    """

    obs_dim = 66
    action_dim = 2

    def __init__(self, drone="DJI M4E", radius=10.0, seed=42, map_mode="continuous",
                 dt=DT_S, v_max=V_MAX_MS, a_max=A_MAX_MS2):
        self.spec = get_spec(drone)
        self.radius = float(radius)
        if self.radius not in RADII:
            raise ValueError(f"Unknown radius {radius}; expected one of {RADII}")
        self.map_mode = map_mode
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.a_max = a_max
        self.rng = np.random.default_rng(seed)
        self.done = True

    def reset(self, *, seed=None, targets=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if targets is None:
            map_seed = int(self.rng.choice(TRAIN_SEEDS))
            self.targets = make_map(map_seed, mode=self.map_mode)
        else:
            self.targets = np.array(targets, dtype=np.float64, copy=True)
            if self.targets.shape != (N_TARGETS, 2):
                raise ValueError(f"expected ({N_TARGETS}, 2) xy pairs")
            if np.any(self.targets < 0.0) or np.any(self.targets > MAP_SPAN_M):
                raise ValueError("target coordinates outside [0, MAP_SPAN_M]")

        self.pos = np.zeros(2, dtype=np.float64)
        self.vel = np.zeros(2, dtype=np.float64)
        self.mask = np.ones(N_TARGETS, dtype=np.int8)
        self.steps = 0
        self.remaining = initial_energy(self.spec)
        self.move_energy_j = 0.0
        self.collect_energy_j = 0.0
        self.distance_m = 0.0
        self.landing = 0.0
        self.done = False
        return self.obs(), self.info()

    def obs(self):
        return encode(self.pos, self.targets, self.mask, self.remaining, self.spec)

    def info(self):
        collected = int(np.sum(self.mask == 0))
        takeoff_e = float(self.spec.takeoff_energy_j)
        landing_e = float(self.landing)
        battery_j = float(self.spec.reserve_energy_j) + float(self.remaining)
        return {
            "success": bool(self.done and self.landing > 0.0 and self.remaining >= 0.0),
            "collected_nodes": collected,
            "steps": self.steps,
            "distance_m": self.distance_m,
            "energy_rem_J": float(self.remaining),
            "battery_remaining_J": battery_j,
            "battery_remaining_pct": 100.0 * battery_j / float(self.spec.initial_full_energy_j),
            "move_energy_J": self.move_energy_j,
            "collect_energy_J": self.collect_energy_j,
            "takeoff_energy_J": takeoff_e,
            "landing_energy_J": landing_e,
            "total_energy_J": takeoff_e + self.move_energy_j + self.collect_energy_j + landing_e,
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("step called after episode end")
        old_pos = self.pos.copy()
        old_mask = self.mask.copy()

        self.pos, self.vel, dist_m, wall = move(
            old_pos, action, prev_vel=self.vel, dt=self.dt, v_max=self.v_max, a_max=self.a_max
        )
        speed_ms = float(np.hypot(self.vel[0], self.vel[1]))
        idx = hits(old_pos, self.pos, self.targets, self.mask, self.radius)
        k = len(idx)
        self.mask[idx] = 0

        move_e = flight_power_w(self.spec, speed_ms) * self.dt
        collect_e = int(k) * float(self.spec.collection_energy_j)
        cost = step_cost(self.spec, speed_ms, k, dt=self.dt)

        self.move_energy_j += move_e
        self.collect_energy_j += collect_e
        self.distance_m += dist_m
        self.remaining -= cost
        self.steps += 1

        before = self.remaining
        self.remaining, term, trunc, bonus = settle(before, self.pos, self.mask, self.steps, self.spec)
        self.landing = before - self.remaining
        self.done = term or trunc

        terms = reward_terms(old_pos, self.pos, self.targets, old_mask, k, cost, wall, bonus)
        return (
            self.obs(),
            float(sum(terms.values())),
            term,
            trunc,
            dict(self.info(), hit_wall=wall, speed_ms=speed_ms, reward_terms=terms),
        )
