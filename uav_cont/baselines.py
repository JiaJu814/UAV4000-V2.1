"""Continuous Greedy baseline: fly straight toward nearest uncollected target (or base) at optimal cruise speed."""
import numpy as np
from .energy import optimal_cruise_energy_per_m
from .reward import nearest


def greedy_action(env) -> np.ndarray:
    """Compute normalized velocity action (ax, ay) in [-1, 1]^2 for continuous Greedy."""
    tgt = nearest(env.pos, env.targets, env.mask)
    delta = tgt - env.pos
    dist = float(np.hypot(delta[0], delta[1]))
    if dist <= 1e-9:
        return np.zeros(2, dtype=np.float32)

    _, opt_v = optimal_cruise_energy_per_m(
        env.spec.hover_power_w, env.spec.cruise_power_20ms_w, env.v_max
    )
    # Slow down cleanly on the final approach step so we land inside the circle/base.
    needed_v = dist / env.dt
    # Leave a braking margin for the next control interval.
    adt = env.a_max * env.dt
    approach = np.sqrt(adt**2 + 2*env.a_max*dist) - adt
    speed = min(opt_v, needed_v, env.v_max, approach)
    vel = (delta / dist) * speed
    return (vel / env.v_max).astype(np.float32)
