from .config import SUCCESS, FAILURE, MAX_STEPS


def settle(remaining, pos, mask, steps, spec):
    if remaining <= 0:
        return remaining, True, False, FAILURE
    if pos == (0, 0) and not mask.any():
        remaining -= spec.landing_energy_j
        if remaining >= 0:
            return remaining, True, False, SUCCESS
        return remaining, True, False, FAILURE
    if steps >= MAX_STEPS:
        return remaining, False, True, 0
    return remaining, False, False, 0
