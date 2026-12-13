import numpy as np
from .config import GRID_SIZE, N_TARGETS

TRAIN_SEEDS = tuple(range(100))
TEST_SEEDS = tuple(range(1000, 1050))

def make_map(seed):
    ids = np.random.default_rng(seed).choice(GRID_SIZE**2 - 1, N_TARGETS, replace=False) + 1
    return np.column_stack(divmod(ids, GRID_SIZE))
