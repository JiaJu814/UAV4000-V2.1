import numpy as np
from .config import get_spec, RADII, N_TARGETS, GRID_SIZE
from .maps import make_map, TRAIN_SEEDS
from .energy import initial_energy
from .observation import encode


class UAVEnv:
    def __init__(self, drone='DJI M4E', radius=0, seed=42):
        self.spec = get_spec(drone)
        self.radius = radius
        self.rng = np.random.default_rng(seed)
        if radius not in RADII:
            raise ValueError("unknown radius")
        self.done = True

    def reset(self, *, seed=None, targets=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if targets is None:
            s = self.rng.choice(TRAIN_SEEDS)
            self.targets = make_map(s)
        else:
            self.targets = np.array(targets, dtype=np.int64, copy=True)
            if self.targets.shape != (N_TARGETS, 2):
                raise ValueError("expected 20 xy pairs")
            if np.any(self.targets < 0) or np.any(self.targets >= GRID_SIZE):
                raise ValueError("target coordinates outside current map")
        self.pos = (0, 0)
        self.mask = np.ones(N_TARGETS, dtype=np.int8)
        self.steps = 0
        self.remaining = initial_energy(self.spec)
        self.done = False
        self.landing = 0.0
        return self.obs(), self.info()

    def obs(self):
        return encode(self.pos, self.targets, self.mask, self.remaining, self.spec)

    def info(self):
        collected = int(np.sum(self.mask == 0))
        move_e = self.steps * self.spec.step_energy_j
        collect_e = collected * self.spec.collection_energy_j
        takeoff_e = self.spec.takeoff_energy_j
        landing_e = self.landing
        # The task budget excludes the reserve and may go negative on the last step.
        battery_j = self.spec.reserve_energy_j + self.remaining
        return {
            'success': self.done and self.landing > 0 and self.remaining >= 0,
            'collected_nodes': collected,
            'steps': self.steps,
            'energy_rem_J': self.remaining,
            'battery_remaining_J': battery_j,
            'battery_remaining_pct': 100.0 * battery_j / self.spec.initial_full_energy_j,
            'move_energy_J': move_e,
            'collect_energy_J': collect_e,
            'takeoff_energy_J': takeoff_e,
            'landing_energy_J': landing_e,
        }


    def _advance(self, action):
        from .geometry import move, hits
        from .energy import step_cost
        old = self.pos
        old_mask = self.mask.copy()
        self.pos, wall = move(old, action)
        idx = hits(self.pos, self.targets, self.mask, self.radius)
        k = len(idx)
        self.mask[idx] = 0
        cost = step_cost(self.spec, k)
        self.remaining -= cost
        self.steps += 1
        return old, old_mask, k, cost, wall


    def step(self, action):
        if self.done:
            raise RuntimeError("step called after episode end")
        old, old_mask, k, cost, wall = self._advance(action)
        from .terminal import settle
        from .reward import reward_terms
        before = self.remaining
        self.remaining, term, trunc, bonus = settle(before, self.pos, self.mask, self.steps, self.spec)
        self.landing = before - self.remaining
        self.done = term or trunc
        terms = reward_terms(old, self.pos, self.targets, old_mask, k, cost, wall, bonus)
        return self.obs(), float(sum(terms.values())), term, trunc, dict(self.info(), hit_wall=wall, reward_terms=terms)
