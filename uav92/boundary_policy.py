"""Opt-in legal-movement constraints for the direction-state DQN pilot.

The environment still accepts all four actions and penalizes wall collisions.
This policy only excludes movements leaving the known square map; it does not
constrain goal direction, return decisions, or repeated legal movements.
"""
import numpy as np
import torch
from .config import GRID_SIZE
from .diagnostic_variants import PersistentDQN


def legal_mask(observations):
    """Torch boolean mask, supporting one observation or a batch."""
    xy = torch.round(observations[..., :2] * (GRID_SIZE-1))
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack((x < GRID_SIZE-1, y > 0, x > 0, y < GRID_SIZE-1),dim=-1)


def constrain(scores, observations):
    return scores.masked_fill(~legal_mask(observations), -torch.inf)


class BoundaryPersistentDQN(PersistentDQN):
    def _greedy_action(self, obs):
        with torch.no_grad():
            state = torch.as_tensor(obs,dtype=torch.float32,device=self.device)
            return int(constrain(self.online(state),state).argmax().item())

    def next_value(self, ns):
        # DQN.update applies this only under no_grad, with unchanged gamma/dones.
        return constrain(self.target(ns),ns).amax(dim=1)

    @torch.no_grad()
    def act_batch(self, observations):
        if not len(observations):return np.empty(0,dtype=np.int64)
        states=torch.as_tensor(np.asarray(observations,dtype=np.float32),device=self.device)
        scores=constrain(self.online(states),states).cpu().numpy()
        actions=scores.argmax(axis=1)
        top=np.partition(scores,-2,axis=1)[:,-2:]
        # Match the existing inference fallback, ignoring masked -inf entries.
        magnitude=np.max(np.where(np.isfinite(scores),np.abs(scores),0),axis=1)
        near=(top[:,1]-top[:,0]) <= 1e-5*(1+magnitude)
        for i in np.flatnonzero(near):actions[i]=self.act(observations[i],explore=False)
        return actions
