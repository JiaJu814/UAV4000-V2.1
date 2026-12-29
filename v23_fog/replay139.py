"""Replay E139 and reused commands with E138's plant-free shared-physics reconstruction."""
import gzip
import json
from time import perf_counter
from .audit138 import traces as archived
from .precheck139 import REF, OUT, read, save, check_freeze
from .replay138 import reconstruct


def traces():
    for s, i, g, t in archived():
        if g in REF:
            yield s, i, g, t
    with gzip.open(OUT/"runs.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            s, i, g, t = json.loads(line)
            yield s, str(i), g, t


def replay():
    check_freeze()
    start = perf_counter()
    rows = {(r["split"], r["seed"], r["group"]): r for r in read(OUT/"pairs.csv")}
    results = []
    for s, i, g, t in traces():
        row = rows.pop((s, i, g))
        a = reconstruct(t)
        assert a["max_axis_error_m"] <= .00000501
        for k in ("first_s", "walls", "speed", "done", "strict_step", "win", "lost_s", "rx_s"):
            assert str(a[k] if a[k] is not None else "") == row[k], (s, i, g, k, a[k], row[k])
        a["energy_diff_J"] = (a["energy_kJ"]-float(row["energy_kJ"]))*1000
        assert abs(a["energy_diff_J"]) < 1e-6
        results.append(dict(split=s, seed=i, group=g, **a))
    assert not rows and len(results) == 1078
    save("replay.csv", results)
    print("shared primitives; matched motion, discovery, events, rx, strict settlement", len(results),
          "max axis error m", max(r["max_axis_error_m"] for r in results),
          "max abs energy delta J", max(abs(r["energy_diff_J"]) for r in results),
          "seconds", perf_counter()-start)


if __name__ == "__main__":
    replay()
