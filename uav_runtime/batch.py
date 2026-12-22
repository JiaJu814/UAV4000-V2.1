"""One process, synchronous CPU physics, one batched policy call per tick."""
from dataclasses import dataclass

import numpy as np

from v21_final.training import dense, env_for, feature_state, rotation


@dataclass
class Transition:
    # The observation AFTER the action, BEFORE any automatic reset.
    next_obs: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    truncated: np.ndarray


class FlightBatch:
    """The only layer aware of V2.1 coordinates, rewards and episode resets."""

    def __init__(self, drone, radius, seed, lanes):
        self.envs = [env_for(drone, radius, seed if i == 0 else
                             np.random.SeedSequence([seed, i])) for i in range(lanes)]
        self.obs = np.stack([feature_state(e, e.reset()[0], e.radius) for e in self.envs])
        self.episodes = self.full = self.success = 0

    def step(self, actions):
        n = len(self.envs)
        if actions.shape != (n, 2) or not np.isfinite(actions).all():
            raise ValueError("Expected one finite 2D action per lane")
        next_obs = np.empty_like(self.obs)
        rewards = np.empty(n, np.float32)
        done = np.empty(n, bool)
        trunc = np.empty(n, bool)
        for i, e in enumerate(self.envs):
            e.prev_rx = e.rx_s
            raw, rew, term, trunc[i], info = e.step(rotation(self.obs[i], actions[i]))
            rewards[i] = dense(e, self.obs[i], rew, info)
            next_obs[i] = feature_state(e, raw, e.radius)
            done[i] = term or trunc[i]  # F17: timeout is a task failure
            if done[i]:
                self.episodes += 1
                self.full += int(not e.mask.any())
                self.success += int(info["success"])
        self.obs = next_obs.copy()
        if done.any():
            self.audit()
        for i in np.flatnonzero(done):
            e = self.envs[i]
            self.obs[i] = feature_state(e, e.reset()[0], e.radius)
        return Transition(next_obs, rewards, done, trunc)

    def audit(self):
        for e in self.envs:
            info = e.info()
            received = float((e.required_s - e.left_s).sum())
            used = float(e.spec.task_available_energy_j) - float(e.remaining)
            if (not np.isclose(received, e.rx_s, atol=1e-6, rtol=0)
                    or e.rx_s > info["elapsed_s"] + 1e-6
                    or not np.isclose(used, info["total_energy_J"], atol=1e-6, rtol=0)):
                raise RuntimeError("V2.1 service or energy accounting mismatch")

    def snapshot(self):
        # Recreate immutable settings from the run manifest. Keep all episode state.
        fields = ("targets", "required_s", "left_s", "rx_s", "hover_s", "pos",
                  "vel", "mask", "steps", "remaining", "move_energy_j",
                  "collect_energy_j", "distance_m", "landing", "done")
        return dict(lanes=[dict(rng=e.rng.bit_generator.state,
                                fields={k: getattr(e, k) for k in fields})
                           for e in self.envs],
                    counters=(self.episodes, self.full, self.success))

    def restore(self, state):
        if len(state["lanes"]) != len(self.envs):
            raise ValueError("Lane count mismatch")
        for i, (env, lane) in enumerate(zip(self.envs, state["lanes"])):
            env.rng.bit_generator.state = lane["rng"]
            for key, value in lane["fields"].items():
                setattr(env, key, value)
            self.obs[i] = feature_state(env, env.obs(), env.radius)
        self.episodes, self.full, self.success = state["counters"]
