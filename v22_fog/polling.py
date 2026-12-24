"""F18. Split a single clipped trajectory at the query events, never reintegrate."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import WORLD


def lens_mask(x, y, start, end, radius_m):
    """The same inclusive predicate for a point list or broadcast grid axes."""
    def inside(center):
        return (x - center[0])**2 + (y - center[1])**2 <= radius_m**2

    return inside(start) & inside(end)


def in_lens(points, start, end, radius_m):
    return lens_mask(points[..., 0], points[..., 1], start, end, radius_m)


def point_at(times, path, t):
    return np.array([np.interp(t, times, axis) for axis in path.T])


def subpath(times, path, lo, hi):
    """Closed endpoints for geometry, positive duration for service."""
    interior = (times > lo) & (times < hi)
    return (np.r_[lo, times[interior], hi],
            np.vstack((point_at(times, path, lo), path[interior], point_at(times, path, hi))))


@dataclass(frozen=True)
class Window:
    start_s: float  # local to this control step, including carried-in windows
    end_s: float
    q_start: np.ndarray  # original trigger location even when carried in
    q_end: Optional[np.ndarray]  # None until the complete handshake

    @property
    def duration(self):
        return self.end_s - self.start_s


@dataclass
class PollingState:
    distance_m: float = 0.
    next_trigger_m: float = WORLD.interval_m
    query_rem_s: float = WORLD.window_s
    q_start: Optional[np.ndarray] = field(default_factory=lambda: np.zeros(2))

    def advance(self, times, path, lengths=None) -> Optional[Window]:
        """At most 50 m per step and 10 m per window, hence at most one window."""
        if lengths is None:
            lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        arc = np.cumsum(lengths)
        needed = self.next_trigger_m - self.distance_m
        self.distance_m += float(arc[-1])
        start = 0.
        if self.query_rem_s == 0.:
            if arc[-1] == 0. or needed > arc[-1] + 1e-9:
                return None
            if needed <= 0.:
                raise AssertionError("missed distance trigger")
            # First crossing, including a threshold followed by stationary chords.
            j = int(np.searchsorted(arc, min(needed, arc[-1]), side="left"))
            before = arc[j-1] if j else 0.
            ratio = min(1., (needed - before) / lengths[j])
            start = float(times[j+1] if ratio == 1. else times[j] + ratio * (times[j+1] - times[j]))
            self.q_start = point_at(times, path, start)
            self.query_rem_s = WORLD.window_s
            self.next_trigger_m += WORLD.interval_m

        origin = self.q_start
        if origin is None:
            raise AssertionError("active window without a trigger location")
        end = min(float(times[-1]), start + self.query_rem_s)
        self.query_rem_s -= end - start
        if self.query_rem_s > 1e-12:
            return Window(start, end, origin, None)
        self.query_rem_s = 0.
        self.q_start = None
        return Window(start, end, origin, point_at(times, path, end))
