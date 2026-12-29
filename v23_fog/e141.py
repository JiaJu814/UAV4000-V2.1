"""One intervention in the frozen C3 controller. No simulator or map access."""
import numpy as np

from .public import Observation
from .track137 import approach
from .track139 import Tracker

THRESHOLDS = (5, 10, 15, 25, 35)
PRIMARY = tuple("A"+str(i) for i in range(5))
FAMILIES = {
    "primary": PRIMARY,
    "three": PRIMARY[:3],
    "guard": ("G0", *PRIMARY[1:]),
    "heavy": tuple(f"H{i}" for i in range(5)),
    "global": ("A0", "B1", "B2", "B3", "B4"),
}
ARMS = ("C3", *PRIMARY, "G0", *FAMILIES["heavy"], *FAMILIES["global"][1:])


def features(frame, delta):
    """Cache pre-action telemetry. Join keys and labels live outside this record."""
    if type(frame) is not Observation or not (delta > 0).any():
        raise ValueError("invalid decision")
    radio = frame.radio.copy()
    pairs = radio[:, :-1, 4] * radio[:, 1:, 4]
    diff = (radio[:, :-1, 0] - radio[:, 1:, 0]) * pairs
    s0 = dict(own=frame.own.tolist(), service=frame.service.tolist(), delta_ack=delta.tolist())
    full = dict(**s0, radio=radio.tolist(), delta_dbm=diff.tolist())
    radio[:, :, 0] = 0
    return dict(S0=s0, S1=dict(**s0, radio=radio.tolist()), R=full)


def parameters(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    global_q = arm in ("C3", "A0") or arm.startswith("B")
    return (5 if arm == "C3" else THRESHOLDS[int(arm[1])],
            "backlog" if global_q else "heavy", not global_q and arm[0] != "H")


class Release(Tracker):
    def __init__(self, arm, path):
        super().__init__("C3", *path)
        self.threshold, self.scope, self.guard = parameters(arm)
        self.snapshot = self.decision = self.release = None
        self.segment = None
        self.in_first = False
        self.exempt_until = -1
        self.suppressed = self.rebrakes = self.same_rebrakes = 0
        self.q_release = self.h_release = None

    def debts(self):
        # Called after Tracker has committed batch/refresh for the current frame.
        d, ack = self.frame.service.astype(float).T
        q = np.maximum(0., d-ack)
        active = self.now-self.refresh[self.batch] < 3
        new = self.batch > self.release if self.release is not None else active
        return q.sum(), q[active].sum(), q[active & new].sum()

    def wait(self, mode):
        # The parent calls this only after all physical, corner and room checks.
        if mode != "hold":
            return super().wait(mode)
        if self.decision is None:
            self.decision, self.segment = self.now, self.leg
            self.snapshot = features(self.frame, self.last-self.previous_ack)
            self.in_first = True
        if self.in_first:
            q, h, _ = self.debts()
            if (h if self.scope == "heavy" else q) <= self.threshold:
                self.release, self.in_first, self.pause = self.now, False, False
                self.q_release, self.h_release = q, h
                if self.guard:
                    self.exempt_until = self.now
                return self.track(17.)
        return super().wait(mode)

    def track(self, cap):
        start, target = self.points[self.leg-1:self.leg+1]
        axis = (target-start)/np.linalg.norm(target-start)
        x, v = self.frame.own[:4].astype(float).reshape(2, 2)
        speed = approach(float((target-x)@axis), max(0., float(v@axis)), cap)
        return axis*(speed/20), "slow" if cap == 15 else "track"

    def step(self, frame):
        self.frame, self.previous_ack = frame, self.last
        self.now = int(frame.own[5]/2.5)
        paused, altered = self.pause, self.altered
        old_max = self.stats["max_leg_stops"]
        u, mode = super().step(frame)
        if self.in_first and mode != "hold":
            self.in_first = False  # C3 left first, e.g. no ACK or no room
        if self.release is None:
            return u, mode
        initiating = mode == "brake" and not paused
        if initiating or mode == "slow":
            _, _, new = self.debts()
            if self.exempt_until >= 0 and (new <= 5 or (initiating and new <= 15)):
                # Undo only an unexecuted candidate, never interrupt a braking ramp.
                self.suppressed += 1
                if initiating:
                    self.stops -= 1
                    self.stats["max_leg_stops"] = old_max
                    self.pause = False
                elif not altered:
                    self.stats["discarded"] -= 1
                if new <= 5 and not altered:
                    self.altered = False
                    return self.nominal(frame.own[:2].astype(float))
                return self.track(15. if new > 5 else 17.)
            if initiating:
                self.rebrakes += 1
                self.same_rebrakes += int(new <= 15)
        return u, mode
