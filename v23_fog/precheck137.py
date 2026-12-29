"""E137 CPU pairing driver. Map information and scoring stay on this side."""
import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from uav_cont.config import SUCCESS
from v22_fog.maps import map_hashes
from v22_fog.reward import settle
from .cluster105 import layout
from .progress108 import Progress
from .public import PublicEnv
from .stop102 import route, build


OUT = Path("experiments/V2.3/E137_precheck")
GROUPS = ("A", "B", "B+直返", "C", "C偏航", "P0+")
SPLITS = dict(dev=range(23000, 23050), old=range(1, 21), random=range(137000, 137020))
VERSION = "E137-public-v1"


def public_done(service, version=None):
    if version is None:
        return False
    if version != VERSION:
        raise ValueError(version)
    a = np.asarray(service)
    if a.shape != (20, 2) or a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError("invalid telemetry")
    d, ack = a.T
    if np.any((d < 0) | (d > 5) | ((d > 0) & (d < 2)) | (ack < 0) | (ack > d)):
        raise ValueError("out of bounds")
    return bool((d > 0).all() and np.array_equal(d, ack))


def public_land(service, xy, energy, step, spec, version=None):
    if not public_done(service, version):
        return False
    return settle(energy, xy, 20, step, spec)[3] == SUCCESS


def random_layout(seed):
    if seed not in SPLITS["random"]:
        raise ValueError(seed)
    i = seed - 137000
    edge = ("S", "N", "S", "N", "WE"[(i//5) % 2])[i % 5]
    rng = np.random.Generator(np.random.PCG64(seed))
    k = int(rng.integers(14, 21))
    pitch, along, inset = rng.uniform(1, 5), rng.uniform(320, 3680), rng.uniform(15, 65)
    j = np.arange(k)
    a, b = along+(j % 5-2)*pitch, inset+(j//5-1.5)*pitch
    if edge in "NE":
        b = 4000-b
    cluster = np.column_stack((a, b) if edge in "NS" else (b, a))
    xy = np.vstack((cluster, rng.uniform(700, 3300, (20-k, 2))))
    need = np.r_[rng.uniform(4.5, 5, k), rng.uniform(2, 5, 20-k)]
    map_hashes(xy, need)
    return xy, need, dict(edge=edge, k=k, pitch=pitch, along=along, inset=inset)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sweep():
    points = route()
    points[-1] = (5, 17)
    actions, pos = build(points)
    assert np.linalg.norm(pos[555]) > 20 >= np.linalg.norm(pos[556])
    return points, actions, pos


def run(split, seed, group, path):
    points, actions, pos = path
    env = PublicEnv(split="dev" if split == "dev" else "diagnostic")
    p = env._plant
    p.audit = True
    meta = dict(k=0)
    if split != "dev":
        if split == "old":
            xy, need = layout(seed)
            meta["k"] = seed
        else:
            xy, need, meta = random_layout(seed)
        p._load_map = lambda _: (xy, need)
    frame = env.reset(seed=seed if split == "dev" else 21000)
    digest = map_hashes(p._targets, p._required_s)
    progress = Progress()
    ctrl = None
    if group not in ("A", "B"):
        from .track137 import Tracker
        ctrl = Tracker(group, points, actions, pos, lambda s: public_done(s, VERSION))
    initial = p.remaining + p.spec.takeoff_energy_j
    j = holds = idle = stalls = mismatch = 0
    gain = max_gap = 0.
    trace = dict(xy=p._targets.tolist(), demand=p._required_s.tolist(),
                 pos=[[0., 0.]], events=[], modes=[], actions=[])
    left = p._required_s.copy()
    first_public = first_strict = pub_landing = None
    brakes = []
    active = None
    for t in range(600):
        if ctrl is None:
            wait = group == "B" and progress(frame, j, holds)
            mode = "corner" if wait else ("idle" if j >= 556 else "scan")
            u = np.zeros(2) if wait else actions[j]
            j += int(not wait)
        else:
            u, mode = ctrl.step(frame)
            wait = mode in ("corner", "hold")
        if mode == "brake" and active is None:
            d = np.linalg.norm(p._targets-p.pos, axis=1)
            eligible = p.discovered & (p.left_s > 0) & (d <= 600)
            active = (p.pos.copy(), eligible, t, float(np.linalg.norm(p.vel)))
        rx = p.rx_s
        frame, reward, term, trunc = env.step(u)
        if active is not None and np.linalg.norm(p.vel) < 1e-6:
            start, eligible, at, speed = active
            outside = np.linalg.norm(p._targets-p.pos, axis=1) > 600
            brakes.append([at, speed, float(np.linalg.norm(p.pos-start)), int(eligible.sum()),
                           int((eligible & outside).sum()), int((eligible & outside & (p.left_s > 0)).sum())])
            active = None
        if ctrl is None:
            assert np.linalg.norm(p.pos-pos[j]) < 1e-6
        if wait:
            holds += 1
            idle += int(rx == p.rx_s)
            gain += p.rx_s-rx
        stalls += int(mode == "idle")
        assert np.isfinite([reward, p.remaining, *p.pos, *p.vel, *u]).all()
        assert np.linalg.norm(p.vel) <= 17.001
        trace["pos"].append(np.round(p.pos, 5).tolist())
        trace["actions"].append(np.asarray(u).tolist())
        trace["modes"].append(mode)
        now = np.where(p.discovered, p.left_s, p._required_s)
        for idx in np.flatnonzero(now != left):
            trace["events"].append([t+1, int(idx), float(now[idx])])
        left = now
        if public_done(frame.service, VERSION):
            if first_public is None:
                first_public = t+1
            if left.any():
                mismatch += 1
                max_gap = max(max_gap, float(left.sum()))
            if pub_landing is None and public_land(frame.service, p.pos, p.remaining+p.landing_energy_j,
                                                   p.steps, p.spec, VERSION):
                pub_landing = t+1
        if first_strict is None and not left.any():
            first_strict = t+1
        if term or trunc:
            break
    assert p.done and len(trace["actions"]) == p.steps
    r = p.stats.finish(p._info(p.visible()))
    assert abs(initial-p.remaining-r["total_energy_j"]) < 1e-6
    assert abs(p._required_s.sum()-left.sum()-p.rx_s) < 1e-6
    k = meta["k"]
    c = int((left[:k] == 0).sum())
    trace.update(brakes=brakes, meta=meta)
    speed = np.linalg.norm(p.vel)
    info = ctrl.audit() if ctrl else {}
    row = dict(split=split, seed=seed, group=group, map_hash=digest.combined, k=k,
               steps=p.steps, elapsed_s=r["elapsed_s"], reason=p.reason, failure=r["failure"] or "",
               win=int(r["success"]), full=int(r["full"]), found=r["found_nodes"],
               done=r["collected_nodes"], first_s=r["first_find20_s"], query=r["query_completed"],
               repeat_pct=100*r["repeat_coverage"], coverage=100*r["coverage"],
               service=100*r["service_fraction"], rx_s=p.rx_s, energy_kJ=r["total_energy_j"]/1000,
               left_kJ=p.remaining/1000, radius=np.linalg.norm(p.pos), terminal_mps=speed, speed=speed,
               holds=holds, idle=idle, wait_rx_s=gain, walls=r["walls"], lost_s=left.sum(),
               cluster_done=c, other_missed=20-k-(r["collected_nodes"]-c),
               added_kJ=0., public_step=first_public, strict_step=first_strict, public_win=int(pub_landing is not None),
               public_land_step=pub_landing, mismatch_steps=mismatch, max_gap_s=max_gap, base_idle=stalls,
               brake_n=len(brakes), brake_exits=sum(b[4] for b in brakes), brake_misses=sum(b[5] for b in brakes),
               slow_steps=trace["modes"].count("slow"), yaw_steps=trace["modes"].count("yaw"),
               direct=info.get("direct", 0), rejected=info.get("rejected", 0), slack=info.get("slack"),
               reserve_j=info.get("reserve_j"), deviation_m=info.get("deviation_m"),
               distance_m=r["distance_m"], hover_s=r["hover_s"], approach_m=r["approach_m"],
               approach_s=r["approach_s"], overlap_s=r["query_overlap_eligible_s"],
               missed_ids=" ".join(str(i+1) for i in np.flatnonzero(left)))
    return row, trace


def compare(rows):
    checks = []
    for split, group, folder in (("dev", "A", "E102_stop"), ("dev", "B", "E108_progress"),
                                 ("old", "A", "E105_cluster"), ("old", "B", "E108_progress/synthetic")):
        refs = read(OUT.parent/folder/"pairs.csv")
        native = read(OUT/f"native-{split}-{group}.csv")
        actual = [r for r in rows if r["split"] == split and r["group"] == group]
        assert len(actual) == len(refs) == len(SPLITS[split])
        for a, b, local in zip(actual, refs, native, strict=True):
            if local != b:
                for key in b:
                    if local[key] != b[key]:
                        # Archived bitwise failures remain failures. Allow only the
                        # independently reproduced, recorded native differences.
                        assert key in ("left_kJ", "rx_s", "service")
                        assert any(d["source"] == folder and d["key"] == b.get("seed", b.get("k"))
                                   and d["field"] == key and d["native"] == local[key]
                                   and d["archive"] == b[key] for d in read(OUT/"native_delta.csv"))
            archive_diff = sum(local[k] != b[k] for k in b)
            for key, value in local.items():
                if str(a[key]) != value:
                    raise AssertionError((folder, a["seed"], key, str(a[key]), value))
            checks.append(dict(split=split, group=group, seed=a["seed"], source=folder, exact_fields=len(b), archive_diff=archive_diff))
    return checks


def check_freeze():
    for line in (OUT/"freeze.txt").read_text().splitlines()[1:]:
        digest, name = line.split()
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest() == digest


def stage(legacy):
    check_freeze()
    start = perf_counter()
    label = "legacy" if legacy else "rest"
    print(datetime.now().astimezone().isoformat(), label, flush=True)
    path = sweep()
    rows = [] if legacy else read(OUT/"legacy.csv")
    if not legacy:
        compare(rows)
        manifest = []
        for seed in SPLITS["random"]:
            xy, need, meta = random_layout(seed)
            for n, ((x, y), demand) in enumerate(zip(xy, need, strict=True), 1):
                manifest.append(dict(seed=seed, **meta, node=n, x=x, y=y, demand_s=demand,
                                     map_hash=map_hashes(xy, need).combined))
        save("scenes.csv", manifest)
    with gzip.open(OUT/f"{label}.jsonl.gz", "wt", encoding="utf8") as f:
        for split, seeds in SPLITS.items():
            for group in GROUPS:
                if legacy != (split != "random" and group in ("A", "B")):
                    continue
                for seed in seeds:
                    r, trace = run(split, seed, group, path)
                    if group != "A":
                        base = next(x for x in rows if x["split"] == split and int(x["seed"]) == seed and x["group"] == "A")
                        assert r["map_hash"] == base["map_hash"]
                        r["added_kJ"] = r["energy_kJ"]-float(base["energy_kJ"])
                    rows.append(r)
                    f.write(json.dumps([split, seed, group, trace], separators=(",", ":"), allow_nan=False)+"\n")
                print(split, group, len(rows), round(perf_counter()-start, 2), flush=True)
    checks = compare(rows)
    if legacy:
        save("legacy.csv", rows)
        save("regression.csv", checks)
        print("exact fields", sum(x["exact_fields"] for x in checks))
    else:
        assert len(rows) == len({(r["split"], int(r["seed"]), r["group"]) for r in rows}) == 540
        save("pairs.csv", rows)
    print(datetime.now().astimezone().isoformat(), "seconds", perf_counter()-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--legacy", action="store_true")
    mode.add_argument("--rest", action="store_true")
    args = parser.parse_args()
    if not args.rest:
        stage(True)
    if not args.legacy:
        stage(False)
