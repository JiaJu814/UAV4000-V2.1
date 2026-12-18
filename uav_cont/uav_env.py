"""Single-UAV 2D continuous-motion environment (Step 1), mirroring uav92.uav_env.UAVEnv."""
import numpy as np
from .config import SERVICE_S, OBS_DIM, RX_W, get_spec, RADII, N_TARGETS, MAP_SPAN_M, DT_S, V_MAX_MS, A_MAX_MS2
from .maps import make_map, TRAIN_SEEDS
from .energy import initial_energy, flight_cost
from .geometry import trajectory, serve
from .observation import encode
from .terminal import settle
from .reward import reward_terms


class UAVContEnv:
    """2D continuous UAV data collection environment with (vx, vy) velocity control.

    Structured so Step 2 (multi-UAV + fog-of-war) and Step 3 (moving targets) can extend
    state/step cleanly without breaking Step 1 contracts.
    """

    obs_dim = OBS_DIM
    action_dim = 2

    def __init__(self, drone="DJI M4E", radius=10.0, seed=42, map_mode="continuous",
                 dt=DT_S, v_max=V_MAX_MS, a_max=A_MAX_MS2, rx_w=RX_W):
        self.spec = get_spec(drone)
        self.radius = float(radius)
        if self.radius not in RADII:
            raise ValueError(f"Unknown radius {radius}; expected one of {RADII}")
        self.map_mode = map_mode
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.rx_w = float(rx_w)
        if self.rx_w < 0 or min(self.dt, self.v_max, self.a_max) <= 0:
            raise ValueError("invalid energy or motion configuration")
        self.rng = np.random.default_rng(seed)
        self.done = True

    def reset(self, *, seed=None, targets=None, service_s=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if targets is None:
            map_seed = int(self.rng.choice(TRAIN_SEEDS))
            self.targets = make_map(map_seed, mode=self.map_mode)
            demand_seed = map_seed
        else:
            demand_seed = seed if seed is not None else int(self.rng.integers(2**32))
            self.targets = np.array(targets, dtype=np.float64, copy=True)
            if self.targets.shape != (N_TARGETS, 2):
                raise ValueError(f"expected ({N_TARGETS}, 2) xy pairs")
            if np.any(self.targets < 0.0) or np.any(self.targets > MAP_SPAN_M):
                raise ValueError("target coordinates outside [0, MAP_SPAN_M]")

        rng = np.random.default_rng([demand_seed, 210])
        self.required_s = (rng.uniform(*SERVICE_S, N_TARGETS) if service_s is None
                           else np.array(service_s, dtype=float, copy=True))
        if self.required_s.shape != (N_TARGETS,) or not np.all(
                (self.required_s >= SERVICE_S[0]) & (self.required_s <= SERVICE_S[1])):
            raise ValueError("expected 20 service times in [2, 5] seconds")
        self.left_s = self.required_s.copy()
        self.rx_s = 0.
        self.hover_s = 0.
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
        return encode(self.pos, self.targets, self.left_s, self.remaining, self.spec, self.vel, self.v_max)

    def info(self):
        collected = int(np.sum(self.mask == 0))
        takeoff_e = float(self.spec.takeoff_energy_j)
        landing_e = float(self.landing)
        battery_j = float(self.spec.reserve_energy_j) + float(self.remaining)
        return {
            "success": bool(self.done and self.landing > 0.0 and self.remaining >= 0.0),
            "collected_nodes": collected,
            "steps": self.steps,
            "elapsed_s": self.steps * self.dt,
            "rx_s": self.rx_s,
            "hover_s": self.hover_s,
            "service_fraction": float(1 - self.left_s.sum()/self.required_s.sum()),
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

        times, path, self.vel, wall = trajectory(
            old_pos, self.vel, action, self.dt, self.v_max, self.a_max)
        self.pos = path[-1].copy()
        durations = np.diff(times)
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        speeds = lengths / durations
        dist_m = float(lengths.sum())
        speed_ms = float(np.linalg.norm(self.vel))
        rx = serve(times, path, self.targets, self.radius, self.left_s)
        self.rx_s += rx
        self.hover_s += float(durations[speeds < 1e-8].sum())
        self.mask[:] = self.left_s > 0.
        k = int(old_mask.sum() - self.mask.sum())
        move_e = flight_cost(self.spec, speeds, durations)
        collect_e = self.rx_w * rx
        cost = move_e + collect_e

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
