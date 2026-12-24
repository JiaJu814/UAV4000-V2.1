"""Seed partition, map identities and lane-independent episode order."""
from collections import Counter
from hashlib import sha256
from operator import index
from typing import NamedTuple

import numpy as np

from uav_cont.maps import make_map as _make_map
from .config import MAPS, WORLD

_HISTORY = ((0, 99), (1000, 1049), (2000, 2019), (3000, 3019), (6000, 6099),
            (7000, 7099), (8000, 8099), (9100, 9107), (13000, 13099), (15000, 18099))
_SPLITS = ("diagnostic", "dev", "test", "train")


def seed_range(split):
    if split not in _SPLITS:
        raise ValueError("unknown map split")
    lo, hi = getattr(MAPS, split)
    return range(lo, hi + 1)


def _check_partitions():
    intervals = list(_HISTORY)
    for name in _SPLITS:
        lo, hi = getattr(MAPS, name)
        if lo > hi or any(lo <= b and a <= hi for a, b in intervals):
            raise AssertionError(f"invalid or overlapping map split: {name}")
        intervals.append((lo, hi))


_check_partitions()


def require_open(seed, split):
    # Never rely on a removable Python assert or a caller-supplied "unlock" flag.
    seed = index(seed)
    if split == "test" or seed in seed_range("test"):
        raise PermissionError("sealed test maps require independent evaluation")
    if seed not in seed_range(split):
        raise ValueError(f"seed {seed} outside {split}")
    return seed


class MapHashes(NamedTuple):
    coordinates: str
    demands: str
    combined: str


def map_hashes(xy, seconds):
    """SHA-256 over fixed-shape, row-major little-endian float64 arrays."""
    xy = np.asarray(xy, dtype="<f8")
    seconds = np.asarray(seconds, dtype="<f8")
    if (xy.shape != (WORLD.n, 2) or not np.isfinite(xy).all()
            or (xy < 0).any() or (xy > WORLD.span_m).any()
            or (np.hypot(xy[:, 0], xy[:, 1]) <= WORLD.landing_m).any()):
        raise ValueError("invalid node coordinates")
    lo, hi = WORLD.service_s
    if seconds.shape != (WORLD.n,) or not ((seconds >= lo) & (seconds <= hi)).all():
        raise ValueError("invalid demand vector")
    a, b = xy.tobytes(), seconds.tobytes()
    return MapHashes(*(sha256(data).hexdigest() for data in (a, b, a + b)))


class MapRegistry:
    """Share one registry across all lanes and open splits of a job."""

    def __init__(self):
        self.manifest = {}
        self._owners = {}

    def check(self, seed, xy, seconds):
        seed = index(seed)
        if seed in seed_range("test"):
            raise PermissionError("sealed map")
        if not any(seed in seed_range(split) for split in ("train", "dev", "diagnostic")):
            raise ValueError("unknown map seed")
        hashes = map_hashes(xy, seconds)
        if self.manifest.get(seed, hashes) != hashes:
            raise ValueError(f"map identity changed for {seed}")
        for name, digest in hashes._asdict().items():
            owner = self._owners.get((name, digest), seed)
            if owner != seed:
                raise ValueError(f"duplicate {name} for {seed} and {owner}")
        self.manifest[seed] = hashes
        for name, digest in hashes._asdict().items():
            self._owners[name, digest] = seed
        return hashes

    def load(self, seed, split):
        seed = require_open(seed, split)
        xy = _make_map(seed)
        rng = np.random.default_rng([seed, MAPS.demand_stream])
        seconds = rng.uniform(*WORLD.service_s, WORLD.n)
        self.check(seed, xy, seconds)
        return xy, seconds


class TrainingPool:
    """Call assign once per simultaneous reset, including the initial batch."""

    def __init__(self, train_seed):
        self.pool_rng = np.random.default_rng([index(train_seed), MAPS.permutation_stream])
        lo, hi = MAPS.train
        self.perm = self.pool_rng.permutation(np.arange(lo, hi + 1, dtype=np.int64))
        self.global_ep_idx = 0
        self.exposure = Counter()

    def assign(self, lanes):
        lanes = sorted(index(i) for i in lanes)
        if len(set(lanes)) != len(lanes) or (lanes and lanes[0] < 0):
            raise ValueError("expected distinct nonnegative lane IDs")
        result = {}
        for lane in lanes:
            seed = int(self.perm[self.global_ep_idx % len(self.perm)])
            require_open(seed, "train")
            result[lane] = seed
            self.exposure[seed] += 1
            self.global_ep_idx += 1
        return result
