"""E11 policies. Inputs are self state, acquired cov40 and public active rows only."""
import numpy as np
from .baseline_scan import ScanPolicy, command, dwell_candidate, waypoints

AXIS = 50. + np.arange(40)*100.


def ask(q, pos, cov, nodes, radius=600):
    if q == 0:
        return True
    if q == 3:
        return not len(nodes.xy) or np.linalg.norm(pos-nodes.xy[0]) > radius
    dx, dy = abs(AXIS-pos[0]), abs(AXIS-pos[1])
    if q == 1:
        # Entire disk of any trigger this step, including every intersected block.
        near = np.maximum(dx-50, 0)**2 + np.maximum(dy[:, None]-50, 0)**2
        return not np.all(cov[near <= (radius+50)**2] == 100)
    if q == 2:
        return cov[dx**2+dy[:, None]**2 <= radius**2].mean() < 95
    raise ValueError(q)


def p0(rd, rc):
    policy = ScanPolicy(rd)
    policy.radius = rc  # dwell geometry only; keep the original detection strips
    return policy


class Fixed:
    def __init__(self, rd, rc, stage=False):
        self.path = waypoints(rd)
        self.cursor, self.sign = 0, 1
        self.finish = p0(rd, rc) if stage else None

    def act(self, pos, vel, nodes):
        if self.finish and nodes.found == 20:
            return self.finish.act(pos, vel, nodes)
        if nodes.phase == 'return':
            return command(-pos)
        if np.linalg.norm(self.path[self.cursor]-pos) <= 25:
            if not 0 <= self.cursor+self.sign < len(self.path):
                self.sign *= -1
            self.cursor += self.sign
        return command(self.path[self.cursor]-pos, cruise=True)


class FrontierPolicy:
    """Markov strip frontier. Recompute from residual coverage on every step."""
    __slots__ = ()

    def act(self, pos, vel, nodes, cov, rd, rc):
        if nodes.phase == 'return':
            return command(-pos)
        if nodes.found == 20:
            return command(nodes.xy[0]-pos)
        urgent = dwell_candidate(pos, vel, nodes, rc)
        if urgent is not None:
            return command(nodes.xy[nodes.ids == urgent][0]-pos)
        # Prefer the first incomplete column of the lowest incomplete band.
        bands = (0, 10, 20, 30, 40) if rd == 600 else (0, 13, 27, 40)
        for i, (lo, hi) in enumerate(zip(bands, bands[1:])):
            cols = np.flatnonzero((cov[lo:hi] < 100).any(axis=0))
            if len(cols):
                x = AXIS[cols[-1 if i % 2 else 0]]
                target = np.array([min(3820., max(180., x)), (lo+hi)*50.])
                return command(target-pos, cruise=True)
        return command(np.array([2000., 2000.])-pos, cruise=True)
