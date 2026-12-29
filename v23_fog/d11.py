"""E142 public policy. No simulator, reward, map, seed or evaluation imports."""
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

OUT = Path("experiments/V2.3/E142_d11")
C = json.loads((OUT/"config.yaml").read_text())
N = C["n"]
AX = np.arange(C["grid"]/2, C["span_m"], C["grid"])
GRID = np.stack(np.meshgrid(AX, AX), axis=-1).reshape(-1, 2)
ROUTE = np.array(C["points"], float)
TAIL = np.r_[np.linalg.norm(np.diff(ROUTE, axis=0), axis=1)[::-1].cumsum()[::-1], 0.]


class Packet(NamedTuple):
    start: tuple
    end: tuple
    ids: tuple
    levels: tuple | None


class Frame(NamedTuple):
    step: int
    xy: tuple
    service: np.ndarray
    packet: Packet | None


def expected(distance):
    return C["dbm_1m"] - C["path_loss"]*np.log10(np.maximum(C["min_m"], distance))


def strength_log(residual, sigma):
    return -.5*(residual/max(sigma, C["sigma_floor"]))**2


def probabilities(logs):
    p = np.exp(logs-logs.max())
    return p/p.sum()


def distances(xy):
    return np.hypot(GRID[:, 0]-xy[0], GRID[:, 1]-xy[1])


class GridFilter:
    """ID-independent uniform priors. Until first contact all silences are shared."""
    def __init__(self, sigma):
        if sigma is not None and sigma not in C["sigma"]:
            raise ValueError("noise")
        self.sigma = sigma
        self.empty = np.zeros(len(GRID))
        self.logs = {}
        self.mean = np.zeros((N, 2))
        self.var = np.zeros((N, 2))
        self.entropy = np.zeros(N)
        self.count = np.zeros(N, int)

    def update(self, q):
        if type(q) is not Packet or (q.levels is None) != (self.sigma is None):
            raise ValueError("unexpected radio fields")
        if len(set(q.ids)) != len(q.ids) or any(not 0 <= i < N for i in q.ids):
            raise ValueError("invalid IDs")
        end = distances(q.end)
        h = np.maximum(distances(q.start), end)
        p = np.clip(.5+(C["rd"]-h)/(2*C["edge"]), C["eps"], 1-C["eps"])
        hit, miss = np.log(p), np.log1p(-p)
        signals = {}
        if q.levels is not None:
            signals = dict(zip(q.ids, q.levels, strict=True))
            reference = expected(end)
        for i in q.ids:
            if i not in self.logs:
                self.logs[i] = self.empty.copy()
            self.count[i] += 1
        for i, logs in self.logs.items():
            logs += hit if i in q.ids else miss
            if i in signals:
                logs += strength_log(signals[i]-reference, self.sigma)
            w = probabilities(logs)
            if abs(w.sum()-1) > 1e-10 or not np.isfinite(w.sum()):
                raise ArithmeticError("bad posterior")
            self.mean[i] = w @ GRID
            self.var[i] = np.maximum(0., w @ GRID2 - self.mean[i]**2)
            self.entropy[i] = -np.sum(w * np.log(np.maximum(w, 1e-300)))
            if not np.isfinite(self.entropy[i]) or not np.isfinite(self.var[i]).all():
                raise ArithmeticError("nonfinite moment")
        self.empty += miss


GRID2 = GRID**2


def fly(delta):
    return delta*(C["speed"]/C["vmax"]/max(1e-12, math.hypot(*delta)))


class Pilot:
    """B/R share the same selector and action law. O requests only a public ID."""
    def __init__(self, arm):
        if arm not in C["arms"]:
            raise ValueError(arm)
        self.arm = arm
        self.grid = (None if arm in ("F", "O") else
                     GridFilter(None if arm == "B" else int(arm[1:])))
        self.leg = self.waits = 0
        self.last = np.zeros(N)
        self.birth = np.full(N, -1)

    def step(self, f):
        if type(f) is not Frame or f.service.shape != (N, 2) or f.service.dtype != np.float32:
            raise ValueError("unexpected public frame")
        if f.packet is not None:
            if not self.arm.startswith("R") and f.packet.levels is not None:
                raise ValueError("binary channel")
            if self.grid is not None:
                self.grid.update(f.packet)
        d, ack = f.service.T
        increased = ack > self.last
        self.last = ack.copy()
        self.birth[(self.birth < 0) & (d > 0)] = f.step
        x = np.asarray(f.xy)
        if self.leg < len(ROUTE)-1 and math.dist(x, ROUTE[self.leg]) <= C["switch_m"]:
            self.leg += 1
        delta = ROUTE[self.leg]-x
        if self.leg == len(ROUTE)-1:
            if math.hypot(*x) <= C["base_m"]:
                return np.zeros(2), "idle", None
            return fly(delta), "return", None
        if self.arm != "F":
            if self.waits < C["wait"] and np.any(increased & (ack < d)):
                self.waits += 1
                return np.zeros(2), "wait", None
            remain = math.ceil((math.hypot(*delta)+TAIL[self.leg])/(C["speed"]*C["dt"]))
            if f.step+remain+C["reserve"] < C["steps"]:
                choices = np.flatnonzero((d > ack) & (f.step-self.birth < C["age"]))
                if len(choices):
                    i = int(choices[np.argmin(self.birth[choices])])
                    if self.arm == "O":
                        return None, "oracle", i
                    target = self.grid.mean[i].copy()
                    mode = "approach"
                    if math.dist(x, target) < C["switch_m"]:
                        axis = self.grid.var[i].argmax()
                        target[axis] += C["probe_m"]*(1 if target[axis] <= C["span_m"]/2 else -1)
                        mode = "probe"
                    return fly(target-x), mode, i
        return fly(delta), "scan", None
