"""E141-only allowlist. Keep E137's finite generator and base registry unchanged."""
from operator import index
from pathlib import Path
import json

import numpy as np

from v22_fog.maps import MapRegistry, map_hashes, seed_range
from .precheck139 import SPLITS, OUT as OLD, fixture, layout, read, scene

OUT = OLD.parent/"E141_hold"
CFG = json.loads((OUT/"config.yaml").read_text())


def interval(key):
    lo, hi = CFG[key]
    return range(lo, hi+1)


OPEN = dict(SPLITS, new=interval("new"))
RESERVED = tuple(interval(k) for k in ("B_reserved", "C_reserved"))


def cluster(seed):
    seed = index(seed)
    if seed not in OPEN["new"]:
        raise PermissionError("not E141-A")
    # Same draw order as random_layout. Only the registered stream changes.
    edge = "SNSNWSNSNE"[(seed-OPEN["new"].start) % 10]
    rng = np.random.Generator(np.random.PCG64(seed))
    k = int(rng.integers(14, 21))
    pitch, along, inset = rng.uniform(1, 5), rng.uniform(320, 3680), rng.uniform(15, 65)
    j = np.arange(k)
    a, b = along+(j % 5-2)*pitch, inset+(j//5-1.5)*pitch
    if edge in "NE":
        b = 4000-b
    front = np.column_stack((a, b) if edge in "NS" else (b, a))
    xy = np.vstack((front, rng.uniform(700, 3300, (20-k, 2))))
    demand = np.r_[rng.uniform(4.5, 5, k), rng.uniform(2, 5, 20-k)]
    return xy, demand, dict(edge=edge, k=k, pitch=pitch, along=along, inset=inset)


class Registry(MapRegistry):
    """Only A is added. Use the same hash owners for dev and new clusters."""
    def check(self, seed, xy, seconds):
        seed = index(seed)
        if seed not in OPEN["new"]:
            return super().check(seed, xy, seconds)
        hashes = map_hashes(xy, seconds)
        if self.manifest.get(seed, hashes) != hashes:
            raise ValueError("identity changed")
        for key in hashes._asdict().items():
            if self._owners.get(key, seed) != seed:
                raise ValueError("duplicate map component")
        self.manifest[seed] = hashes
        self._owners.update(dict.fromkeys(hashes._asdict().items(), seed))
        return hashes

    def load(self, seed, split):
        if split == "new":
            xy, need, _ = cluster(seed)
            self.check(seed, xy, need)
            return xy, need
        if split != "dev":
            raise PermissionError(split)
        return super().load(seed, split)


def prepare():
    base = {(r["split"], r["seed"]): r for r in read(OLD/"pairs.csv") if r["group"] == "C3"}
    reg, jobs = Registry(), []
    for split, seeds in OPEN.items():
        for seed in seeds:
            meta = {}
            ref = base.get((split, str(seed)))
            if split == "dev":
                xy, need = reg.load(seed, split)
            elif split == "old":
                xy, need = layout(seed)
            elif split == "fixture":
                xy, need = fixture(seed)
            elif split == "random":
                xy, need, meta = scene(seed)
            else:
                xy, need, meta = cluster(seed)
                reg.check(seed, xy, need)
            digest = map_hashes(xy, need)
            if split != "new":
                if not ref or ref["map_hash"] != digest.combined:
                    raise ValueError((split, seed, "E139 mismatch"))
                for key in digest._asdict().items():
                    reg._owners.setdefault(key, (split, seed))
            jobs.append((split, seed, xy, need, digest, meta, ref))
    if len(jobs) != 138 or len(base) != 98 or any(
            s in seed_range("test") for s in OPEN["new"]):
        raise ValueError("invalid partitions")
    return jobs
