"""Episode termination and base landing energy settlement for continuous 2D plane."""
import numpy as np
from .config import MAX_STEPS, SUCCESS, FAILURE, BASE_LAND_RADIUS_M


def settle(remaining, pos, mask, steps, spec):
    """Settle terminal/truncation status and return (new_remaining, terminated, truncated, bonus)."""
    in_base = float(np.hypot(pos[0], pos[1])) <= BASE_LAND_RADIUS_M
    all_collected = not np.any(mask)

    if all_collected and in_base:
        after_land = float(remaining) - float(spec.landing_energy_j)
        if after_land >= 0.0:
            return after_land, True, False, SUCCESS
        return after_land, True, False, FAILURE

    if remaining <= 0.0:
        return float(remaining), True, False, FAILURE

    if steps >= MAX_STEPS:
        return float(remaining), False, True, FAILURE

    return float(remaining), False, False, 0.0
