"""Reproduce the archived dev demands with separate FP64 multiply/add."""
import csv
import numpy as np
from pathlib import Path
from .maps import MapRegistry, map_hashes

ROOT = Path('experiments/V2.2')
with (ROOT/'E04_reward_B/Y_raw.csv').open(encoding='utf-8-sig') as f:
    LOCK = {int(r['map_seed']):r for r in csv.DictReader(f) if r['steps']=='160000'}


def archived(seed):
    if seed not in range(23000,23050):
        raise ValueError(seed)
    xy, native = MapRegistry().load(seed,'dev')
    seconds = np.random.default_rng([seed,210]).random(20)*3.0+2.0
    hashes = map_hashes(xy,seconds)._asdict()
    if not all(LOCK[seed][k] == v for k,v in hashes.items()):
        raise ValueError('not the archived dev map')
    if np.any(abs(seconds-native) > np.spacing(native)):
        raise ValueError('difference exceeds 1 ULP')
    return xy, seconds, native
