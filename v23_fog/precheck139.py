"""E139 driver. Frozen E137/E138 inputs remain read-only. Diagnostics never enter control."""
import csv
import gzip
import hashlib
import json
from datetime import datetime
from time import perf_counter

import numpy as np
from v22_fog.maps import map_hashes
from .cluster105 import layout
from .precheck137 import OUT as OLD, SPLITS as MAIN, VERSION, public_done, public_land, read, sweep
from .precheck138 import OUT as PREV, SPLITS as FROZEN, fixture as original_fixture, scene
from .public import PublicEnv
from .track137 import Tracker as Original
from .track138 import Tracker as Legacy
from .track139 import Tracker

OUT = OLD.parent/"E139_ablation"
REF = ("B", "P0+", "C2", "P2+")
NEW = ("C3", "P3")
GROUPS = REF + ("LX", "L0", "L1", "L2", "F") + NEW
SPLITS = dict(MAIN, fixture=FROZEN["fixture"]+("NE1", "NE2", "NE3"))
EXTRA = ("risk_lock", "filtered", "recent_fast", "exhausted", "discarded")


def fixture(name):
    if name in FROZEN["fixture"]:
        return original_fixture(name)
    xy, need = original_fixture("CE5")
    if name in ("NE1", "rounded"):
        need[-1] = 4.5
        xe = 2550-np.hypot(150, 500)+(3700/220)*(.5+need[-1]-5e-8)
        y = 500+np.sqrt(600**2-(xe-2050)**2)
        xy[-1] = (2050, y if name == "NE1" else round(y, 6))
    elif name == "NE2":
        xy[-2], need[-2] = xy[-1], need[-1]
        xy[-1], need[-1] = (3000, 500), 4.9
    elif name == "NE3":
        xy = np.array([(850, 1098.5)]*4 + [(1600, 500), (2100, 500), (2600, 500)]
                      + [(3450, 15)]*13, float)
        need[:] = 5.
    else:
        raise ValueError(name)
    map_hashes(xy, need)
    return xy, need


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
    if group not in GROUPS or (seed not in SPLITS[split] and (split, seed) != ("fixture", "rounded")):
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
    from .progress108 import Progress
    progress = Progress()
    ctrl = None
    if group != "B":
        policy = Legacy if group in ("C2", "P2+") else Original if group == "P0+" else Tracker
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
    row.update({k: info.get(k) for k in EXTRA}, source="live")
    return row, trace


def main():
    check_freeze()
    start = perf_counter()
    print(datetime.now().astimezone().isoformat(), flush=True)
    path = sweep()
    ref = {(r["split"], r["seed"], r["group"]): r for r in read(PREV/"pairs.csv")}
    base = {(r["split"], r["seed"]): float(r["energy_kJ"])
            for r in read(OLD/"pairs.csv") if r["group"] == "A"}
    rows = []
    steps = missions = 0
    with gzip.open(OUT/"runs.jsonl.gz", "wt", encoding="utf8") as f:
        for split, seeds in SPLITS.items():
            for seed in seeds:
                digest = None
                for group in GROUPS:
                    key = split, str(seed), group
                    if group in REF and key in ref:
                        row = dict(ref[key], **dict.fromkeys(EXTRA), source="E138")
                    else:
                        row, trace = run(split, seed, group, path)
                        if split in MAIN:
                            row["added_kJ"] = row["energy_kJ"]-base[split, str(seed)]
                        f.write(json.dumps([split, seed, group, trace], separators=(",", ":"), allow_nan=False)+"\n")
                        steps += row["steps"]
                        missions += 1
                    digest = digest or row["map_hash"]
                    assert row["map_hash"] == digest
                    rows.append(row)
            print(split, missions, steps, perf_counter()-start, flush=True)
    assert missions == 698 and len(rows) == 1078
    save("pairs.csv", rows)
    print(datetime.now().astimezone().isoformat(), "seconds", perf_counter()-start)


if __name__ == "__main__":
    main()
