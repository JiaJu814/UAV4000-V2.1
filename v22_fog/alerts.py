"""Local rules only. A pause is a request to the runner at the next safe tick."""
from collections import deque
from dataclasses import dataclass, field
import math
from statistics import median

PERIOD = 5
STALL = 300
MIN_DISK_GIB = 5
MAX_RAM_PERCENT = 95
WINDOW = 120
MOTION_WARMUP = 40000
NO_RX_PRINT_S = 30


@dataclass
class MotionWindow:
    rx_s: float
    path: deque = field(default_factory=lambda: deque(maxlen=WINDOW + 1))
    hits: int = 0


def stale(status, now):
    return (status.get("state") == "running"
            and now - status.get("heartbeat", 0) > 2 * PERIOD)


class Alerts:
    def __init__(self, emit):
        self.emit = emit
        self.pause = False
        self.losses = deque(maxlen=20)
        self.best = None
        self.memory_hits = 0
        self.lanes = {}
        self.previous_episode = set()
        self.raised = set()

    def warn(self, kind, value, severe=False, **extra):
        self.pause |= severe
        self.emit(dict(kind=kind, value=value, pause=severe, **extra))

    def resources(self, sample, idle_s, heartbeat_gap):
        self.memory_hits = self.memory_hits + 1 if sample["ram_pct"] >= MAX_RAM_PERCENT else 0
        for key, bad, value, severe in (
            ("disk_low", sample["disk_gib"] < MIN_DISK_GIB, sample["disk_gib"], True),
            ("memory_high", self.memory_hits >= 3, sample["ram_pct"], True),
            ("no_progress", idle_s >= STALL, idle_s, True),
            ("heartbeat_gap", heartbeat_gap > 2 * PERIOD, heartbeat_gap, False),
        ):
            if bad and key not in self.raised:
                self.raised.add(key)
                self.warn(key, value, severe)
            if not bad:
                self.raised.discard(key)

    def loss(self, value):
        if not math.isfinite(value):
            self.warn("nonfinite_loss", str(value), True)
            return
        magnitude = abs(value)
        if len(self.losses) == 20 and magnitude > 10 * max(1., median(self.losses)):
            self.warn("loss_spike", value)
        self.losses.append(magnitude)

    def validation(self, win):
        if self.best is not None and self.best - win >= .20 - 1e-12:
            self.warn("dev_drop_pp", 100 * (self.best - win))
        self.best = max(win, self.best or 0.)

    def snapshot(self):
        return dict(lanes=[(i,w.rx_s,list(w.path),w.hits) for i,w in self.lanes.items()],
                    previous=sorted(self.previous_episode), losses=list(self.losses), best=self.best)

    def restore(self, state):
        self.lanes = {i:MotionWindow(rx,deque(path,maxlen=WINDOW+1),hits)
                      for i,rx,path,hits in state["lanes"]}
        self.previous_episode = set(state["previous"])
        self.losses = deque(state["losses"],maxlen=20)
        self.best = state["best"]

    def motion(self, i, env, global_steps, warmup=0):
        # FlightBatch resets a terminated lane before the observer sees it.
        lane = self.lanes.get(i)
        if env.steps == 0:
            self.previous_episode.discard(i)
            if lane and lane.hits:
                self.previous_episode.add(i)
            lane = self.lanes[i] = MotionWindow(env.rx_s)
        elif env.discovered.all() and not env.left_s.any():
            self.lanes.pop(i, None)
            self.previous_episode.discard(i)
            return
        elif lane is None or lane.rx_s != env.rx_s:
            self.previous_episode.discard(i)
            lane = self.lanes[i] = MotionWindow(env.rx_s)
        path = lane.path
        path.append(tuple(map(float, env.pos)))
        if len(path) != WINDOW + 1:
            return
        x, y = zip(*path)
        span = math.hypot(max(x)-min(x), max(y)-min(y))
        wall = any(max(axis) <= 5 or min(axis) >= 3995 for axis in (x, y))
        arc = sum(math.dist(a, b) for a, b in zip(path, list(path)[1:]))
        if wall and span <= 5:
            kind = "boundary_stall"
        elif span <= 250 and arc >= max(300, 3 * span):
            kind = "circling"
        else:
            kind = "no_rx"
        if kind == "no_rx" or global_steps < max(MOTION_WARMUP, warmup):
            lane.hits = 0
        else:
            lane.hits += 1 + int(i in self.previous_episode)
        self.previous_episode.discard(i)
        persistent = sorted(k for k, other in self.lanes.items() if other.hits >= 2)
        severe = i in persistent and len(persistent) >= 2
        self.warn(kind, WINDOW, severe, lane=i, map_seed=env.map_seed,
                  persistent_lanes=persistent,
                  path_m=list(path), span_m=span, distance_m=arc)
        last = path[-1]
        path.clear()
        path.append(last)
