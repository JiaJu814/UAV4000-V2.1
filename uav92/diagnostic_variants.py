"""Opt-in state/exploration variants; never enabled by the full-training entrypoint."""
import numpy as np
from .config import GRID_SIZE
from .agents.dqn import DQN
from .agents.networks import QNet


def nearest_first(obs):
    """Keep all 64 fields; stable ties preserve the original node index."""
    out = np.array(obs, dtype=np.float32, copy=True)
    xy = out[4:44].reshape(20, 2).copy()
    mask = out[44:64].copy()
    distance = np.abs(np.rint(xy * (GRID_SIZE - 1))).sum(axis=1)
    distance[mask == 0] = np.inf
    order = np.argsort(distance, kind='stable')
    out[4:44] = xy[order].ravel()
    out[44:64] = mask[order]
    return out


class PersistentDQN(DQN):
    """Epsilon decision in fixed-length blocks, random direction held within a block.

    Both random and greedy modes have the same block length, avoiding a
    length-biased increase in random-step probability. Greedy actions are still
    recomputed every step. Only random actions avoid leaving the map.
    """
    def __init__(self, cfg, seed, device='cpu', persistence=8, net=QNet):
        super().__init__(cfg, seed, device, net=net)
        if persistence < 1:
            raise ValueError('persistence must be positive')
        self.persistence = persistence
        self.stats = dict(random_steps=0, greedy_steps=0, random_blocks=0,
                          greedy_blocks=0, boundary_resamples=0)
        self.reset_exploration()

    def reset_exploration(self):
        self.left = 0
        self.random_mode = False
        self.direction = None

    def _valid(self, obs):
        x, y = np.rint(np.asarray(obs[:2]) * (GRID_SIZE - 1)).astype(int)
        return np.array([a for a, ok in enumerate((x < GRID_SIZE-1, y > 0,
                         x > 0, y < GRID_SIZE-1)) if ok], dtype=np.int64)

    def _greedy_action(self, obs):
        return super().act(obs, explore=False)

    def act(self, obs, explore=False, step=0):
        if not explore:
            # Evaluation never changes the pending training exploration block.
            return self._greedy_action(obs)
        if self.left == 0:
            epsilon = max(self.cfg.epsilon_end, self.cfg.epsilon_start -
                          (self.cfg.epsilon_start-self.cfg.epsilon_end) * step / self.cfg.decay_steps)
            self.random_mode = self.rng.random() < epsilon
            self.left = self.persistence
            if self.random_mode:
                self.direction = int(self.rng.choice(self._valid(obs)))
                self.stats['random_blocks'] += 1
            else:
                self.stats['greedy_blocks'] += 1
        self.left -= 1
        if self.random_mode:
            valid = self._valid(obs)
            if self.direction not in valid:
                self.direction = int(self.rng.choice(valid))
                self.stats['boundary_resamples'] += 1
            self.stats['random_steps'] += 1
            return self.direction
        self.stats['greedy_steps'] += 1
        return self._greedy_action(obs)
