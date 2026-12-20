"""Same route ordering and bounded edge recovery for each learned policy."""
import numpy as np
from collections import deque

def tour(targets):
    points = np.vstack(([0.0, 0.0], targets))
    mat = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    I, J = np.triu_indices(21, 2)
    best = 10000000000.0
    for start in range(1, 21):
        perm = [0, start]
        rem = set(range(1, 21)) - {start}
        while rem:
            nxt = min(rem, key=lambda i: (mat[perm[-1], i], i))
            perm.append(nxt)
            rem.remove(nxt)
        path = np.array(perm + [0])
        for _ in range(200):
            a, b, c, d = (path[I], path[I + 1], path[J], path[J + 1])
            delta = mat[a, c] + mat[b, d] - mat[a, b] - mat[c, d]
            x = delta.argmin()
            if delta[x] > -1e-08:
                break
            path[I[x] + 1:J[x] + 1] = path[I[x] + 1:J[x] + 1][::-1]
        cost = mat[path[:-1], path[1:]].sum()
        if cost < best - 1e-07:
            best = cost
            order = path[1:-1] - 1
    return order

def ordered(e, o):
    if e.steps == 0:
        e.order = tour(e.targets)
    left = np.flatnonzero(e.mask)
    if len(left) < 2:
        return o
    rel = e.targets - e.pos
    order = left[np.argsort(np.hypot(rel[left, 0], rel[left, 1]), kind='stable')]
    target = next((j for j in e.order if e.mask[j]))
    i = int(np.argmax(order == target))
    if not i:
        return o
    x = o.copy()
    xy = x[4:44].reshape(20, 2)
    xy[[0, i]] = xy[[i, 0]]
    x[[44, 44 + i]] = x[[44 + i, 44]]
    x[64:66] = rel[target] / max(np.linalg.norm(rel[target]), 1e-09)
    return x

def trapped(p, rx):
    if len(p) < 7 or rx[-1] > rx[0] + 1e-09:
        return False
    p = np.asarray(p)
    return bool((np.any(p.max(0) <= 1e-06) or np.any(p.min(0) >= 4000 - 1e-06)) and np.linalg.norm(np.ptp(p, axis=0)) <= 2)

class Recover:

    def __init__(self, policy, route=False, cap=None):
        self.policy = policy
        self.route = route
        self.cap = cap
        self.log = []

    def __call__(self, e, o):
        if e.steps == 0:
            self.p = deque(maxlen=7)
            self.rx = deque(maxlen=7)
            self.end = 0
            self.focus = None
        self.p.append(e.pos.copy())
        self.rx.append(e.rx_s)
        x = ordered(e, o) if self.route else o
        if e.mask.any():
            if self.focus is not None and (not e.mask[self.focus]):
                self.end = 0
                self.focus = None
            if not self.end > e.steps and trapped(self.p, self.rx):
                self.focus = int(np.argmin(np.linalg.norm(e.targets - e.pos - x[4:6] * 4000, axis=1)))
                assert e.mask[self.focus]
                self.end = e.steps + 8
                self.log.append([e.steps, self.focus])
            if e.steps < self.end:
                delta = e.targets[self.focus] - e.pos
                dist = np.linalg.norm(delta)
                v = min(e.v_max, dist / e.dt, np.sqrt(25 + 4 * dist) - 5)
                return (delta / max(dist, 1e-09) * v / e.v_max).astype(np.float32)
        a = self.policy(e, x)
        if self.cap:
            a = a / max(1, np.linalg.norm(a) * 20 / self.cap)
        return a
