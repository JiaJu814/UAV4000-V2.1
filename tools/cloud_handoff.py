"""Validate the portable V2.3 handoff. Default mode reads only Git files."""
import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/V2.3"
DATA = EXP / "E136_silence/query_windows.csv"
ARMS = ("independent", "persistent")
FIELDS = ("arm", "seed", "tick", "start_x", "start_y", "end_x", "end_y", "reply_mask")


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def expected():
    result = {}
    for row in records(EXP / "E134_fixed/pairs.csv"):
        key = row["arm"], int(row["seed"]), int(row["node"])
        if key in result or not 1 <= key[2] <= 20:
            raise ValueError(key)
        result[key] = int(row["tick"])
    if Counter(k[0] for k in result) != Counter(independent=194, persistent=381):
        raise ValueError("Unexpected E134 sample counts")
    return result


def export():
    """Local maintainer only. Extract public poll events, never the full replay."""
    import numpy as np
    from v22_fog.maps import MapRegistry
    from v22_fog.polling import in_lens
    from v23_fog.bearing113 import windows

    rows = []
    for arm in ARMS:
        with np.load(ROOT / "outputs/V23/E126" / arm / "replay126.npz", allow_pickle=False) as f:
            nodes, actions = f["nodes"], f["actions"]
        if actions.shape != (50, 600, 2) or not np.isfinite(actions).all():
            raise ValueError(arm)
        registry = MapRegistry()
        for i, sequence in enumerate(actions):
            seed = 23000 + i
            xy, _ = registry.load(seed, "dev")
            if not np.array_equal(nodes[i], xy):
                raise ValueError((arm, seed))
            seen = 0
            for t, _, w in windows(sequence):
                mask = sum(1 << int(j) for j in np.flatnonzero(in_lens(xy, w.q_start, w.q_end, 600.)))
                rows.append((arm, seed, t, *w.q_start, *w.q_end, mask))
                seen |= mask
                if seen == (1 << 20) - 1:
                    break
    temp = DATA.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    check(temp)
    temp.replace(DATA)


def check(path=DATA):
    counts, last, fourth = Counter(), {}, {}
    for row in records(path):
        arm, seed, tick = row["arm"], int(row["seed"]), int(row["tick"])
        group = arm, seed
        if not last.get(group, 0) < tick <= 600:
            raise ValueError((group, tick))
        last[group] = tick
        mask = int(row["reply_mask"])
        if not 0 <= mask < 2**20 or not all(0 <= float(row[k]) <= 4000 for k in FIELDS[3:7]):
            raise ValueError(row)
        for i in range(20):
            if mask & (1 << i):
                key = arm, seed, i + 1
                counts[key] += 1
                if counts[key] == 4:
                    fourth[key] = tick
    if set(last) != {(a, s) for a in ARMS for s in range(23000, 23050)} or fourth != expected():
        raise ValueError("Inconsistent E126/E134 polling history")
    print(f"OK: {len(last)} flights, {len(fourth)} fourth-response ticks match E134")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Rebuild from local E126 files")
    if parser.parse_args().export:
        export()
    else:
        check()
