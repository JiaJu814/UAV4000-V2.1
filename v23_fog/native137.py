"""Rebuild the missing caches in isolation, call original frozen functions unchanged."""
import shutil
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from v22_fog.maps import MapRegistry
from v22_fog import queue
from . import scan100, cost107, cluster105
from .progress108 import Progress
from .precheck137 import OUT, read, save, route


def native():
    start = perf_counter()
    with TemporaryDirectory(dir=OUT) as tmp, ExitStack() as stack:
        root = OUT / tmp.split("/")[-1]
        cache = root/"E91"
        cache.mkdir()
        registry = MapRegistry()
        maps = [registry.load(i, "dev") for i in range(23000, 23050)]
        xy, need = map(np.array, zip(*maps))
        np.savez(cache/"independent-margin.npz", nodes=xy, left=need[:, None])
        for module in (scan100, cost107, cluster105):
            stack.enter_context(patch.object(module, "CACHE", cache))
        lock = queue.exclusive
        stack.enter_context(patch.object(queue, "exclusive", lambda: lock(root)))
        src = ("E102_stop", "E108_progress", "E105_cluster", "E108_progress/synthetic")
        a, b, c, d = [root/name for name in src]
        for sub in (a,b,c,d):
            sub.mkdir()
        points = route()
        points[-1] = (5,17)
        scan100.evaluate(a, points, stationary_at=556)
        cost107.paired(b, Progress())
        cluster105.evaluate(c)
        cluster105.evaluate(d, Progress())
        differences = []
        for folder, name in zip(src, ("dev-A", "dev-B", "old-A", "old-B"), strict=True):
            output = root/folder/"pairs.csv"
            shutil.copyfile(output, OUT/f"native-{name}.csv")
            for r, ref in zip(read(output), read(OUT.parent/folder/"pairs.csv"), strict=True):
                for key, val in ref.items():
                    if r[key] != val:
                        differences.append(dict(source=folder, key=r.get("seed", r.get("k")),
                                                field=key, native=r[key], archive=val,
                                                delta=float(r[key])-float(val)))
        if differences:
            save("native_delta.csv", differences)
        print("native differences", len(differences), {r["field"] for r in differences},
              max((abs(r["delta"]) for r in differences),default=0.))
    print("seconds", perf_counter()-start)


if __name__ == "__main__":
    native()
