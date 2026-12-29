"""E138 driver. Frozen E137 inputs remain read-only. Diagnostics never enter control."""
import csv
import gzip
import hashlib
import json
from datetime import datetime
from functools import lru_cache
from time import perf_counter

import numpy as np
from v22_fog.maps import map_hashes
from .cluster105 import layout
from .precheck137 import OUT as OLD, SPLITS as MAIN, VERSION, public_done, public_land, read, sweep
from .progress108 import Progress
from .public import PublicEnv
from .track137 import Tracker as Original
from .track138 import Tracker

OUT = OLD.parent/"E138_repair"
NEW = ("C2", "P2+")
GROUPS = ("B", "B+直返", "C", "C偏航", "P0+") + NEW
SPLITS = dict(MAIN, fixture=("CE1", "CE2", "CE2T", "CE4", "CE5"))


def fixture(name):
    need = np.full(20, 5.)
    if name == "CE1":
        pts = [(1920+j%5, 2094+j//5) for j in range(18)] + [(500, 500), (3500, 3500)]
    elif name == "CE2":
        pts = [(1000, 15)]*10 + [(2800, 15)]*10
    elif name == "CE2T":
        pts = [(800, 15)]*7 + [(2000, 15)]*6 + [(3200, 15)]*7
    elif name == "CE4":
        pts = [(1500, 1098.5)]*10 + [(2900, 15)]*10
    elif name == "CE5":
        need[:4], need[4:19], need[19] = 4.75, 2., 2.117792840230
        exit_x = 2550-np.hypot(150, 500)+(3700/220)*(.5+need[19]-5e-8)
        y = 500+np.sqrt(600**2-(exit_x-2000)**2)
        pts = [(730+i, 500) for i in range(4)] + [(800+100*i, 500) for i in range(15)] + [(2000, y)]
    else:
        raise ValueError(name)
    xy = np.array(pts, float)
    map_hashes(xy, need)
    return xy, need


@lru_cache(None)
def scene(seed):
    rows = [r for r in read(OLD/"scenes.csv") if int(r["seed"]) == seed]
    assert [int(r["node"]) for r in rows] == list(range(1, 21))
    xy = np.array([[r["x"], r["y"]] for r in rows], float)
    need = np.array([r["demand_s"] for r in rows], float)
    assert {r["map_hash"] for r in rows} == {map_hashes(xy, need).combined}
    return xy, need, dict(k=int(rows[0]["k"]))


def check_freeze():
    for line in (OUT/"freeze.txt").read_text().splitlines()[1:]:
        digest, path = line.split()
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(path)


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(split, seed, group, path):
    if group not in GROUPS or seed not in SPLITS[split]:
        raise ValueError((split, seed, group))
    points, actions, pos = path
    env = PublicEnv(split="dev" if split == "dev" else "diagnostic")
    p = env._plant
    p.audit = True
    meta = dict(k=0)
    if split != "dev":
        if split == "old":
            xy, need = layout(seed)
            meta["k"] = seed
        elif split == "fixture":
            xy, need = fixture(seed)
        else:
            xy, need, meta = scene(seed)
        p._load_map = lambda _: (xy, need)
    frame = env.reset(seed=seed if split == "dev" else 21000)
    digest = map_hashes(p._targets, p._required_s)
    progress = Progress()
    ctrl = None
    if group != "B":
        policy = Tracker if group in NEW else Original
        ctrl = policy(group, points, actions, pos, lambda s: public_done(s, VERSION))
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
               added_kJ=None, public_step=first_public, strict_step=first_strict, public_win=int(pub_landing is not None),
               public_land_step=pub_landing, mismatch_steps=mismatch, max_gap_s=max_gap, base_idle=stalls,
               brake_n=len(brakes), brake_exits=sum(b[4] for b in brakes), brake_misses=sum(b[5] for b in brakes),
               slow_steps=trace["modes"].count("slow"), yaw_steps=trace["modes"].count("yaw"),
               direct=info.get("direct", 0), rejected=info.get("rejected", 0), slack=info.get("slack"),
               reserve_j=info.get("reserve_j"), deviation_m=info.get("deviation_m"),
               distance_m=r["distance_m"], hover_s=r["hover_s"], approach_m=r["approach_m"],
               approach_s=r["approach_s"], overlap_s=r["query_overlap_eligible_s"],
               missed_ids=" ".join(str(i+1) for i in np.flatnonzero(left)))
    row.update(short_lock=info.get("short_lock"), max_leg_stops=info.get("max_leg_stops"))
    return row, trace


def main():
    check_freeze()
    start = perf_counter()
    print(datetime.now().astimezone().isoformat(), flush=True)
    path = sweep()
    ref = {(r["split"], int(r["seed"]), r["group"]): r for r in read(OLD/"pairs.csv")}
    rows = []
    steps = missions = 0
    with gzip.open(OUT/"runs.jsonl.gz", "wt", encoding="utf8") as f:
        for split, seeds in SPLITS.items():
            for seed in seeds:
                digest = None
                for group in GROUPS:
                    if split in MAIN and group not in NEW:
                        row = dict(ref[split, seed, group], short_lock=None, max_leg_stops=None)
                    else:
                        row, trace = run(split, seed, group, path)
                        if split in MAIN:
                            row["added_kJ"] = row["energy_kJ"]-float(ref[split, seed, "A"]["energy_kJ"])
                        f.write(json.dumps([split, seed, group, trace], separators=(",", ":"), allow_nan=False)+"\n")
                        steps += row["steps"]
                        missions += 1
                    digest = digest or row["map_hash"]
                    assert row["map_hash"] == digest
                    rows.append(row)
            print(split, missions, steps, perf_counter()-start, flush=True)
    assert missions == 215 and len(rows) == 665
    save("pairs.csv", rows)
    print(datetime.now().astimezone().isoformat(), "seconds", perf_counter()-start)


if __name__ == "__main__":
    main()
