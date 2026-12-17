"""66D continuous state encoding: Euclidean nearest-first ordering + unit goal direction."""
import numpy as np
from .config import MAP_SPAN_M, N_TARGETS
from .energy import return_cost


def encode(pos, targets, mask, remaining, spec) -> np.ndarray:
    """Encode continuous 2D UAV state into a 66D float32 vector.

    Layout (identical semantics to uav92 66D so StateTrunk 1/sqrt(20) scaling applies directly):
        [0:2]   Normalized UAV position (x, y) / MAP_SPAN_M
        [2]     Remaining task energy ratio (clipped >= 0)
        [3]     Estimated minimum return-to-base energy ratio
        [4:44]  20 target relative coordinates (dx, dy) / MAP_SPAN_M sorted by Euclidean distance
        [44:64] 20 target uncollected masks (1 = uncollected, 0 = collected), sorted accordingly
        [64:66] Continuous unit direction vector (dx/d, dy/d) to nearest uncollected target (or base)
    """
    p = np.asarray(pos, dtype=np.float64).reshape(2)
    rel = (targets - p[None, :]) * mask[:, None]
    dists = np.hypot(rel[:, 0], rel[:, 1])
    dists_sort = np.where(mask > 0, dists, np.inf)
    order = np.argsort(dists_sort, kind="stable")

    out = np.zeros(66, dtype=np.float32)
    out[0:2] = p / MAP_SPAN_M
    out[2] = max(0.0, float(remaining) / spec.task_available_energy_j)
    out[3] = float(return_cost(spec, p)) / spec.task_available_energy_j
    out[4:44] = (rel[order] / MAP_SPAN_M).ravel()
    out[44:64] = mask[order]

    if out[44] > 0:
        goal_delta = rel[order[0]]
    else:
        goal_delta = -p
    goal_dist = float(np.hypot(goal_delta[0], goal_delta[1]))
    if goal_dist > 1e-9:
        out[64:66] = goal_delta / goal_dist
    return out
