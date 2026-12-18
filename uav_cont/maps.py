"""Map generator for continuous 2D UAV plane (supports both continuous and grid-aligned seeds)."""
import numpy as np
from uav92.maps import TRAIN_SEEDS, TEST_SEEDS, make_map as make_grid_map
from uav92.config import STEP_M
from .config import MAP_SPAN_M, N_TARGETS, BASE_LAND_RADIUS_M


VAL_SEEDS = tuple(range(3000, 3020))

def make_map(seed: int, mode: str = "continuous") -> np.ndarray:
    """Return (N_TARGETS, 2) float64 target coordinates in metres within [0, MAP_SPAN_M]^2.

    Args:
        seed: Deterministic map seed.
        mode:
            - "continuous": Uniformly sampled continuous coordinates outside base landing zone.
            - "grid_aligned": Exact same target coordinates (in metres) as uav92 for 1-to-1 comparison.
    """
    if mode == "grid_aligned":
        return make_grid_map(seed).astype(np.float64) * STEP_M
    if mode != "continuous":
        raise ValueError(f"Unknown map mode: {mode}")

    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < N_TARGETS:
        cand = rng.uniform(0.0, MAP_SPAN_M, size=2)
        if np.hypot(cand[0], cand[1]) <= BASE_LAND_RADIUS_M:
            continue
        pts.append(cand)
    return np.asarray(pts, dtype=np.float64)


__all__ = ["TRAIN_SEEDS", "VAL_SEEDS", "TEST_SEEDS", "make_map"]
