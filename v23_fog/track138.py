"""E138. Public telemetry only. No radio ranging, maps, rewards or future frames."""
from math import ceil

import numpy as np

from .track137 import EPS, LAND, STEP_J, ZERO, Tracker as Sweep, approach, direct_plan


class Tracker(Sweep):
    def __init__(self, group, points, actions, pos, complete=None):
        if group not in ("C2", "P2+"):
            raise ValueError(group)
        super().__init__(group, points, actions, pos, complete)
        self.stops = self.complete_frames = 0
        self.age = np.zeros(20, dtype=int)
        self.stats.update(short_lock=0, max_leg_stops=0, yaw_peak_m=0.)

    def step(self, frame):
        own = np.asarray(frame.own, float)
        service = np.asarray(frame.service)
        if (own.ndim != 1 or len(own) < 6 or service.shape != (20, 2)
                or not np.isfinite(own).all() or not np.isfinite(service).all()):
            raise ValueError("invalid public frame")
        if self.home is not None:
            return (self.home.pop(0), "direct") if self.home else (ZERO, "idle")

        x, v = own[:2], own[2:4]
        energy, step = own[4], int(own[5]/2.5)
        speed = np.linalg.norm(v)
        d, ack = service.astype(float).T
        increased = ack > self.last
        growing = bool(increased.any())
        self.last = ack.copy()
        backlog = np.maximum(0., d-ack).sum()
        if growing:
            self.blocked = False
        elif self.waited:
            self.blocked = True
        self.waited = False

        # Commit the waypoint even when a previous intervention froze j.
        if (self.leg < len(self.points) and speed < 1e-6
                and np.linalg.norm(self.points[self.leg]-x) < EPS):
            self.j = self.ends[self.leg]
            self.leg += 1
            self.altered = self.pause = False
            self.stops = 0
        if self.leg == len(self.points):
            return ZERO, "idle"

        self.age += d > 0
        if self.group == "P2+" and self.complete is not None and self.complete(service):
            self.complete_frames += 1
            if self.complete_frames == 1 and np.any(increased & (self.age <= 2)):
                self.stats["short_lock"] = 1
            if (self.complete_frames >= 3 and not self.stats["short_lock"]
                    and self.leg < len(self.points)-1):
                plan = direct_plan(x, v)
                if plan and self.room(len(plan), step, energy):
                    self.stats.update(direct=step, slack=600-step-len(plan),
                                      reserve_j=energy-STEP_J*len(plan)-LAND)
                    self.home = plan
                    return self.home.pop(0), "direct"
                self.stats["rejected"] += 1
        else:
            self.complete_frames = 0

        start, target = self.points[self.leg-1:self.leg+1]
        axis = (target-start)/np.linalg.norm(target-start)
        length = float((target-x)@axis)
        deviation = float(np.linalg.norm(target-x-length*axis))
        self.stats["deviation_m"] = max(self.stats["deviation_m"], deviation)
        if deviation >= EPS or length < -EPS:
            raise ValueError(("off sweep", self.leg, x, length, deviation))
        corner = self.leg > 1 and np.linalg.norm(x-start) < EPS and speed < 1e-6
        if (corner and backlog > 0 and not self.blocked and self.waits < 40
                and self.room(557-self.j, step, energy)):
            return self.wait("corner")
        if self.leg == len(self.points)-1:
            return self.nominal(x)

        tail = 556-self.ends[self.leg]
        remaining = tail+max(4, ceil(max(0., length)/42.5))+4
        busy = growing and backlog > 5
        if self.pause:
            if speed > 1e-6:
                return ZERO, "brake"
            if busy and self.waits < 40 and self.room(remaining+1, step, energy):
                return self.wait("hold")
            self.pause = False
        can_slow = (busy and speed > 1e-6 and length > speed**2/4+42.5
                    and self.room(remaining+1, step, energy))
        if can_slow and backlog > 15 and self.stops < 4:
            braking = ceil(speed/5)
            after = tail+max(4, ceil((length-speed**2/4)/42.5))+4
            if self.room(braking+after, step, energy):
                self.stops += 1
                self.stats["max_leg_stops"] = max(self.stats["max_leg_stops"], self.stops)
                self.altered = self.pause = True
                return ZERO, "brake"
        if not self.altered:
            u, mode = self.nominal(x)
            if not can_slow or np.linalg.norm(u)*20 <= 15:
                return u, mode
            self.altered = True
        w = approach(length, max(0., float(v@axis)), 15. if can_slow else 17.)
        return axis*(w/20), "slow" if can_slow else "track"
