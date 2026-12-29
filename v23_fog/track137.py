"""Closed-loop four-line tracker. Inputs are public telemetry and the nominal sweep."""
from math import ceil
import numpy as np

from .progress108 import Progress

ZERO = np.zeros(2)
LAND = 1013.1579
STEP_J = 145.5*2.5  # conservative flight power bound plus single-link power
EPS = .003          # metres, includes float32 state rounding


def travel(v, w):
    """One step to an attainable speed w, including the end of the ramp."""
    return 2.5*w-(w-v)*abs(w-v)/4


def approach(distance, speed, cap):
    """Largest next speed leaving enough range for full continuous braking."""
    if distance <= speed**2/4+.001:
        return 0.
    lo = max(0., speed-5)
    hi = max(lo, min(cap, speed+5))
    if travel(speed, hi)+hi**2/4 <= distance:
        return hi
    for _ in range(40):
        mid = (lo+hi)/2
        if travel(speed, mid)+mid**2/4 <= distance:
            lo = mid
        else:
            hi = mid
    return lo


def direct_plan(x, v):
    speed = np.linalg.norm(v)
    stop = x+v*speed/4
    d = np.linalg.norm(stop)
    if d < 150 or (stop < 0).any() or (stop > 4000).any():
        return None
    n = max(4, ceil((d-18.5)/42.5))
    cruise = (18.5/d-1)*stop/(50*n)
    ramp = np.arange(1, 5)/4
    return [ZERO]*ceil(speed/5)+[s*cruise for s in np.r_[ramp, np.ones(n-4), 1-ramp]]


def excursion(direction, x):
    axis = int(np.argmin(abs(direction)))
    u = np.zeros(2)
    u[axis] = -.2 if x[axis] <= 2000 else .2
    return [u, ZERO, -u, ZERO]


class Tracker:
    def __init__(self, group, points, actions, pos, complete):
        self.group, self.complete = group, complete
        self.points, self.actions, self.pos = np.array(points, float), actions, pos
        self.ends = [int(np.argmin(np.linalg.norm(pos[:557]-x, axis=1))) for x in points]
        self.leg = 1
        self.j = self.waits = 0
        self.last = np.zeros(20)
        self.progress = Progress()
        self.altered = self.stopped = self.blocked = self.waited = False
        self.pause = self.yawed = False
        self.yaw = []
        self.home = None
        self.stats = dict(direct=0, rejected=0, slack=None, reserve_j=None, deviation_m=0.)

    def audit(self):
        return self.stats.copy()

    def step(self, frame):
        own = frame.own.astype(float)
        x, v = own[:2], own[2:4]
        energy, step = own[4], int(own[5]/2.5)
        d, ack = frame.service.astype(float).T
        growing = bool((ack > self.last).any())
        self.last = ack.copy()
        backlog = np.maximum(0., d-ack).sum()
        if growing:
            self.blocked = False
        elif self.waited:
            self.blocked = True
        self.waited = False
        if self.home is not None:
            return (self.home.pop(0), "direct") if self.home else (ZERO, "idle")

        # A route once certified safe is independent of the unknown map.
        if (self.group in ("B+直返", "P0+") and self.j < self.ends[-2]
                and self.complete(frame.service)):
            plan = direct_plan(x, v)
            if plan and self.room(len(plan), step, energy):
                self.stats.update(direct=step, slack=600-step-len(plan),
                                  reserve_j=energy-STEP_J*len(plan)-LAND)
                self.home = plan
                return self.home.pop(0), "direct"
            self.stats["rejected"] += 1

        if self.group == "B+直返":
            if self.progress(frame, self.j, self.waits):
                self.waits += 1
                return ZERO, "corner"
            self.j += 1
            return self.actions[self.j-1], "scan" if self.j <= 556 else "idle"

        speed = np.linalg.norm(v)
        if self.leg < len(self.points) and speed < 1e-6 and np.linalg.norm(self.points[self.leg]-x) < EPS:
            self.j = self.ends[self.leg]
            self.leg += 1
            self.altered = self.stopped = self.pause = self.yawed = False
        if self.leg == len(self.points):
            return ZERO, "idle"

        start, target = self.points[self.leg-1:self.leg+1]
        axis = (target-start)/np.linalg.norm(target-start)
        length = float((target-x)@axis)
        lateral = target-x-length*axis
        deviation = float(np.linalg.norm(lateral))
        self.stats["deviation_m"] = max(self.stats["deviation_m"], deviation)
        if self.yaw:
            return self.yaw.pop(0), "yaw"
        assert deviation < EPS and length >= -EPS, (self.leg, x, length, deviation)
        corner = self.leg > 1 and np.linalg.norm(x-start) < EPS and speed < 1e-6
        if (corner and backlog > 0 and not self.blocked and self.waits < 40
                and self.room(557-self.j, step, energy)):
            return self.wait("corner")
        if self.leg == len(self.points)-1:
            return self.nominal(x)

        # Reserve a rest-to-rest sweep suffix, including the original final leg.
        tail = 556-self.ends[self.leg]
        remaining = tail+max(4, ceil(max(0., length)/42.5))+4
        busy = growing and backlog > 5
        if self.pause:
            if speed > 1e-6:
                return ZERO, "brake"
            if self.leg > 1 and busy and not self.yawed and self.group in ("C偏航", "P0+") and self.room(remaining+4, step, energy):
                self.yawed = True
                self.yaw = excursion(axis, x)
                return self.yaw.pop(0), "yaw"
            if busy and self.waits < 40 and self.room(remaining+1, step, energy):
                return self.wait("hold")
            self.pause = False
        can_slow = (busy and speed > 1e-6 and length > speed**2/4+42.5
                    and self.room(remaining+1, step, energy))
        if can_slow and backlog > 15 and not self.stopped:
            braking = ceil(speed/5)
            after = tail+max(4, ceil((length-speed**2/4)/42.5))+4
            if self.room(braking+after, step, energy):
                self.altered = self.stopped = self.pause = True
                return ZERO, "brake"
        if can_slow and speed >= 15:
            self.altered = True
        if not self.altered:
            return self.nominal(x)
        cap = 15. if can_slow else 17.
        w = approach(length, max(0., float(v@axis)), cap)
        return axis*(w/20), "slow" if can_slow else "track"

    def nominal(self, x):
        # Cross-check progress against the public position, correct along-track error.
        delta = self.pos[self.j]-x
        u = self.actions[self.j].copy()
        if np.linalg.norm(delta) > .001 and np.linalg.norm(u) > 0:
            u += delta/50
            u *= min(1., .85/np.linalg.norm(u))
        self.j += 1
        return u, "scan"

    def wait(self, mode):
        self.waits += 1
        self.waited = True
        return ZERO, mode

    @staticmethod
    def room(steps, now, energy):
        return now+steps <= 600 and energy >= steps*STEP_J+LAND+1
