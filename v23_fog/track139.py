"""E139. Public telemetry only. No radio ranging, maps, rewards or future frames."""
from math import ceil

import numpy as np

from .track137 import EPS, LAND, STEP_J, ZERO, Tracker as Sweep, approach, direct_plan


class Tracker(Sweep):
    def __init__(self, group, points, actions, pos, complete=None):
        if group not in ("LX", "L0", "L1", "L2", "F", "C3", "P3"):
            raise ValueError(group)
        super().__init__(group, points, actions, pos, complete)
        self.stops = self.complete_frames = 0
        self.age = np.zeros(20, dtype=int)
        self.stats.update(short_lock=0, max_leg_stops=0, yaw_peak_m=0.)

        self.fresh = group in ("F", "C3", "P3")
        self.fixed = group in ("C3", "P3")
        self.batch = np.full(20, -1)
        self.refresh = np.full(601, -10)
        self.fast = np.full(20, -100)
        self.first_line = np.zeros(20, bool)
        self.stats.update(risk_lock=0, filtered=0, recent_fast=0, exhausted=0, discarded=0)

    def preview(self, x):
        """Same correction as track137.nominal, without committing the cursor."""
        delta = self.pos[self.j]-x
        u = self.actions[self.j].copy()
        if np.linalg.norm(delta) > .001 and np.linalg.norm(u) > 0:
            u += delta/50
            u *= min(1., .85/np.linalg.norm(u))
        return u

    def step(self, frame):
        own = np.asarray(frame.own[:6], float)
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
        debt = np.maximum(0., d-ack)
        backlog = debt.sum()
        heavy = backlog
        if self.fresh:
            # Undiscovered rows have zero debt. A single link may serve a batch serially.
            new = (d > 0) & (self.batch < 0)
            self.batch[new] = step
            self.refresh[self.batch[new | increased]] = step
            heavy = debt[step-self.refresh[self.batch] < 3].sum()
        completed = increased & (d == ack)
        if speed > 15:
            self.fast[completed] = step
            self.first_line[completed] = self.leg <= 2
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
        if self.group != "C3" and self.complete is not None and self.complete(service):
            self.complete_frames += 1
            if self.complete_frames == 1:
                if self.group in ("L1", "F") and np.any(increased & (self.age <= 2)):
                    self.stats["short_lock"] = 1
                if self.group in ("L2", "P3"):
                    recent = step-self.fast < 15
                    self.stats["recent_fast"] = int(recent.sum())
                    self.stats["risk_lock"] = int(recent.sum() >= 2 or (recent & self.first_line).any())
            required = 3 if self.group in ("L0", "F") else 1
            if (self.complete_frames >= required and not self.stats["short_lock"]
                    and not self.stats["risk_lock"]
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
        candidate = can_slow and backlog > 15 and self.stops < 4
        if candidate and heavy <= 15:
            self.stats["filtered"] += 1
        if candidate and heavy > 15 and self.waits >= 40:
            self.stats["exhausted"] += 1
        if candidate and heavy > 15 and (not self.fixed or self.waits < 40):
            braking = ceil(speed/5)
            after = tail+max(4, ceil((length-speed**2/4)/42.5))+4
            if self.room(braking+after, step, energy):
                self.stops += 1
                self.stats["max_leg_stops"] = max(self.stats["max_leg_stops"], self.stops)
                self.altered = self.pause = True
                return ZERO, "brake"
        if not self.altered:
            u = self.preview(x)
            if not can_slow or np.linalg.norm(u)*20 <= 15:
                self.j += 1
                return u, "scan"
            self.stats["discarded"] += 1
            if not self.fixed:  # retain E138 cursor side effect only for ablation
                self.j += 1
            self.altered = True
        w = approach(length, max(0., float(v@axis)), 15. if can_slow else 17.)
        return axis*(w/20), "slow" if can_slow else "track"
