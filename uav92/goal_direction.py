"""Opt-in nearest-first observation plus explicit current-goal direction."""
import numpy as np
from torch import nn
from .diagnostic_variants import nearest_first


def encode_direction(obs, enabled=True):
    """Append sign(dx), sign(dy); a zero-padded control has the same shape.

    Select the nearest uncollected node with original-index tie breaking before
    sorting. After collection, the goal is the base. No action is prescribed.
    """
    ordered = nearest_first(obs)
    if enabled:
        delta = ordered[4:6] if ordered[44] > 0 else -ordered[:2]
        direction = np.sign(delta)
    else:
        direction = np.zeros(2, dtype=np.float32)
    return np.concatenate((ordered, direction)).astype(np.float32)


class DirectionQNet(nn.Sequential):
    """Only the input width changes; hidden layers and output match QNet."""
    def __init__(self):
        super().__init__(nn.Sequential(nn.Linear(66, 256), nn.ReLU(),
                                      nn.Linear(256, 256), nn.ReLU()),
                         nn.Linear(256, 4))
