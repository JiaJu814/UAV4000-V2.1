"""Local CPU only. All simulator truth, hashes and scores stay in the driver."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from v22_fog.maps import map_hashes
from .e141 import ARMS, Release, Tracker, parameters
from .e141_maps import CFG, OUT, Registry, prepare
from .e141_stats import export, save
from .precheck137 import VERSION, public_done, sweep
from .public import PublicEnv

path = lru_cache(None)(sweep)
PART = OUT/".partial"


def validate():
    if np.__version__ != CFG["numpy"] or not __debug__:
        raise RuntimeError("require frozen NumPy and assertions")
    for file,skip in (("freeze.txt",1),("sources.sha256",0)):
        for line in (OUT/file).read_text().splitlines()[skip:]:
            digest, name = line.split()
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)


def d04(r):
    return (.1*(20*r["done"]-.001*r["step_cost_J"]-2*r["walls"]+(150 if r["win"] else -100))
            +1.2*r["rx_s"]-.2*r["steps"]+.08*r["coverage_pct"]+.4*r["found"])


def run(job, arm):
    split, seed, xy, need, digest, _, ref = job
    env = PublicEnv(split="dev" if split=="dev" else "diagnostic")
    p = env._plant
    p.audit, p.registry = True, Registry()
    if split=="new":
        p._load_map = lambda s: p.registry.load(s,"new")
    elif split!="dev":
        p._load_map = lambda s: (xy,need)
    frame = env.reset(seed=seed if split!="fixture" else 21000)
    if map_hashes(p._targets,p._required_s)!=digest:
        raise ValueError("unregistered geometry")
    ctrl = Tracker("C3",*path()) if arm=="C3" else Release(arm,path())
    initial = p.remaining+p.spec.takeoff_energy_j
    modes, trace = Counter(), []
    total = 0.
    bad = mismatch = brakes = 0
    last = None
    while not p.done:
        u, mode = ctrl.step(frame)
        velocity = p.vel.copy()
        frame, reward, term, trunc = env.step(u)
        if not np.isfinite([*u,*p.pos,*p.vel,p.remaining,reward]).all():
            raise ValueError("nonfinite")
        bad += int(np.linalg.norm(u)>.850001 or np.linalg.norm(p.vel)>17.0001
                   or np.linalg.norm(p.vel-velocity)>5.0001 or ctrl.waits>40
                   or ctrl.stops>4 or np.any((p.pos<0)|(p.pos>4000)))
        brakes += int(mode=="brake" and last!="brake")
        modes[mode] += 1
        last = mode
        total += reward
        mismatch += int(public_done(frame.service,VERSION) and (not p.discovered.all() or p.left_s.any()))
        trace.append([mode,*u.tolist(),*p.pos.tolist(),*p.vel.tolist(),p.remaining,p.rx_s,reward,term,trunc])
    info = p.stats.finish(p._info(p.visible()))
    remaining = np.where(p.discovered,p.left_s,need)
    assert abs(initial-p.remaining-info["total_energy_j"])<1e-6
    assert abs(need.sum()-remaining.sum()-p.rx_s)<1e-6 and p.steps<=600
    tau,scope,guard = parameters(arm)
    row = dict(split=split,seed=seed,map_hash=digest.combined,arm=arm,threshold_s=tau,scope=scope,
               guard=int(guard),decision=getattr(ctrl,"decision",None),segment=getattr(ctrl,"segment",None),
               early_release=getattr(ctrl,"release",None),Q_s=getattr(ctrl,"q_release",None),
               H_s=getattr(ctrl,"h_release",None),win=int(info["success"]),full=int(info["full"]),
               safe_return=int(np.linalg.norm(p.pos)<=20 and p.remaining>=0),
               reason=p.reason,failure=info["failure"] or "",steps=p.steps,elapsed_s=info["elapsed_s"],
               energy_kJ=info["total_energy_j"]/1000,initial_kJ=initial/1000,
               step_cost_J=p.flight_energy_j+p.query_energy_j+p.rx_energy_j,return_d04=total,
               coverage_pct=100*info["coverage"],service_pct=100*info["service_fraction"],
               rx_s=p.rx_s,found=info["found_nodes"],done=info["collected_nodes"],lost_s=remaining.sum(),
               hold=modes["hold"],corner=modes["corner"],slow=modes["slow"],brakes=brakes,
               rebrakes=getattr(ctrl,"rebrakes",0),same_rebrakes=getattr(ctrl,"same_rebrakes",0),
               suppressed=getattr(ctrl,"suppressed",0),walls=info["walls"],direct=modes["direct"],
               violations=bad+info["walls"]+modes["direct"],mismatch_steps=mismatch,
               distance_m=info["distance_m"],hover_s=p.hover_s,radius_m=float(np.linalg.norm(p.pos)),
               historical_match=int(p.steps==int(ref["steps"]) and abs(info["total_energy_j"]/1000-float(ref["energy_kJ"]))<1e-8) if ref else None)
    row["d04_error"] = abs(d04(row)-total)
    if row["d04_error"]>1e-8:
        raise ValueError(("D04 mismatch",row))
    return row,trace,getattr(ctrl,"snapshot",None)


def batch(job, smoke):
    rows, traces = [], {}
    for arm in (ARMS[:4] if smoke else ARMS):
        row, trace, snap = run(job,arm)
        if arm=="C3":
            base = trace
        if arm=="A0":
            public = snap
        row["equal_C3"] = int(trace==base)
        row["snapshot_match"] = int(arm=="C3" or public==snap)
        row["trace_sha256"] = hashlib.sha256(json.dumps(trace,allow_nan=False).encode()).hexdigest()
        if not smoke:
            traces[arm] = [[t[0],*t[3:5],t[8]] for t in trace]
        rows.append(row)
    packet = dict(split=job[0],seed=job[1],rows=rows,features=public,traces=traces)
    if not smoke:
        target = PART/f"{job[0]}-{job[1]}.json.gz"
        with gzip.open(target.with_suffix(".tmp"),"wt") as f:
            json.dump(packet,f,allow_nan=False,separators=(",",":"))
        target.with_suffix(".tmp").replace(target)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--assemble",action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    print(datetime.now().astimezone().isoformat(), "smoke",args.smoke,flush=True)
    validate()
    jobs = prepare()
    if args.smoke:
        subset = [j for j in jobs if j[1] in CFG["smoke"]]
        for job in subset:
            rows = batch(job,True)
            assert rows[1]["equal_C3"] and all(r["snapshot_match"] and not r["violations"] for r in rows)
            print(job[1],[(r["arm"],r["steps"],r["win"],r["return_d04"]) for r in rows])
        assert len(subset)==5
        print("5 maps x 4 arms, finite, elapsed_s",time.perf_counter()-start)
        return
    if not args.assemble:
        PART.mkdir(exist_ok=False)
        save("maps.csv",[dict(split=s,seed=i,**d._asdict(),**{k:m.get(k) for k in
                         ("edge","k","pitch","along","inset")}) for s,i,_,_,d,m,_ in jobs])
        with ProcessPoolExecutor(CFG["workers"]) as pool:
            futures = [pool.submit(batch,j,False) for j in jobs]
            for n,f in enumerate(as_completed(futures),1):
                result = f.result()
                print(n,result[0]["split"],result[0]["seed"],len(result),sum(r["steps"] for r in result),
                      round(time.perf_counter()-start,3),flush=True)
    rows = []
    with gzip.open(OUT/"observations.jsonl.gz","wt") as obs, gzip.open(OUT/"runs.jsonl.gz","wt") as trace:
        for s,i,xy,need,_,_,_ in jobs:
            with gzip.open(PART/f"{s}-{i}.json.gz","rt") as f:
                packet = json.load(f)
            rows.extend(packet["rows"])
            obs.write(json.dumps(dict(split=s,seed=i,features=packet["features"]),allow_nan=False)+"\n")
            trace.write(json.dumps(dict(split=s,seed=i,xy=xy.tolist(),need=need.tolist(),traces=packet["traces"]),
                                   separators=(",",":"),allow_nan=False)+"\n")
    assert len(rows)==CFG["episodes"]
    export(rows)
    print(datetime.now().astimezone().isoformat(),"episodes",len(rows),"steps",sum(r["steps"] for r in rows),
          "max return error",max(r["d04_error"] for r in rows),"elapsed_s",time.perf_counter()-start)


if __name__ == "__main__":
    main()
