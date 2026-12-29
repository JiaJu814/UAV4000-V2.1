"""D11 simulator. Only detached Frame data may cross to Pilot."""
from typing import NamedTuple

import numpy as np
from uav_cont.geometry import serve
from v22_fog.fog_env import FogEnv
from v22_fog.polling import in_lens
from .public import _Plant
from .d11 import C, Frame, Packet, N


class Counts(NamedTuple):
    found: int
    completed: int
    goal = None
    phase = "unshaped"


class Dual(_Plant):
    def __init__(self):
        super().__init__("dev", 0)
        if self.config.radius_m != C["rd"] or self.config.horizon != C["steps"]:
            raise ValueError("mission drift")

    def reset(self, *, seed):
        if not C["first"] <= seed <= C["last"]:
            raise PermissionError("dev50 only")
        super().reset(seed=seed)
        self.demand = np.zeros(N)
        self.packet = None
        self.queries = 0

    def visible(self):
        # Skip legacy distance-sorted table, including the hidden step goal.
        return Counts(int(self.discovered.sum()), int((self.discovered & (self.left_s == 0)).sum()))

    def _receive(self, times, path):
        ids = np.flatnonzero(self.discovered & (self.left_s > 0))
        if not len(ids):
            return 0.
        left = self.left_s[ids]
        used = serve(times, path, self._targets[ids], C["rc"], left)
        self.ack[ids] += self.left_s[ids]-left
        self.left_s[ids] = left
        return used

    def _link(self, times, path, lengths):
        self.packet = None
        self.poly = times, path
        return super()._link(times, path, lengths)

    def _answer(self, window):
        from .d11 import expected
        ids = np.flatnonzero(in_lens(self._targets, window.q_start, window.q_end, C["rd"]))
        cells, fresh = FogEnv._answer(self, window)
        self.queries += 1
        self.after = window.end_s
        self.packet = Packet(tuple(window.q_start), tuple(window.q_end), tuple(map(int, ids)), None)
        self.nominal = expected(np.linalg.norm(self._targets[ids]-window.q_end, axis=1))
        self.draw = self.noise.standard_normal(N)[ids]
        self.demand[ids] = self._required_s[ids]
        return cells, fresh

    def frame(self, arm):
        packet = self.packet
        if packet is not None and arm.startswith("R"):
            dbm = (self.nominal+int(arm[1:])*self.draw).astype(np.float32)
            packet = packet._replace(levels=tuple(map(float, dbm)))
        public = np.column_stack((self.demand, self.ack)).astype(np.float32)
        public.flags.writeable = False
        return Frame(self.steps, tuple(self.pos.astype(np.float32)), public, packet)
