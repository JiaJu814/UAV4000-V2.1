"""E142 single process driver. Truth is restricted to simulator, scoring and isolated O."""
import argparse
import gzip
import hashlib
import json
import math
import platform
import resource
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from v22_fog.maps import map_hashes
from v22_fog.polling import subpath
from .d11 import C, OUT, GridFilter, N, Pilot, fly
from .d11_env import Dual
from .d11_stats import METHODS, describe, node_metrics, read, save, summarize


def validate():
    if not __debug__ or np.__version__ != C["numpy"]:
        raise RuntimeError("assertions and pinned NumPy required")
    for manifest, skip in (("freeze.txt",1),("sources.sha256",0)):
        for line in (OUT/manifest).read_text().splitlines()[skip:]:
            digest, name = line.split()
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)


def identities():
    return {int(r["seed"]): tuple(r[k] for k in ("coordinates","demands","combined"))
            for r in read(OUT.parent/"E141_hold/maps.csv") if r["split"]=="dev"}


def reward_sum(r):
    return (.1*(20*r["done"]-.001*r["step_J"]-2*r["walls"]+(150 if r["win"] else -100))
            +1.2*r["rx_s"]-.2*r["steps"]+.08*r["coverage_pct"]+.4*r["found"])


def intersections(path, xy):
    """Minimum over physical chords, including stationary or single point paths."""
    if len(path)==1:
        return np.linalg.norm(xy-path[0],axis=1) <= C["rc"]
    v = np.diff(path, axis=0)
    rel = xy[:, None, :]-path[:-1]
    t = np.clip((rel*v).sum(2)/np.maximum(1e-30,(v*v).sum(1)),0,1)
    return ((np.square(rel-t[...,None]*v).sum(2))<=C["rc"]**2+1e-9).any(1)


class Events:
    def __init__(self):
        self.born = np.full(N, -1)
        self.enter = np.full(N, -1)
        self.rx = np.full(N, -1)
        self.start_J = np.zeros(N)
        self.used_J = np.zeros(N)

    def score(self, p, cost):
        t = p.steps
        new = p.discovered & (self.born < 0)
        self.born[new] = t
        self.start_J[new] = cost
        self.rx[(self.rx < 0) & (p.ack > 0)] = t
        times, path = p.poly
        for mask, fresh in ((p.discovered & ~new,False),(new,True)):
            ids = np.flatnonzero(mask & (self.enter < 0))
            if not len(ids):
                continue
            points = path
            if fresh:
                points = (subpath(times,path,p.after,times[-1])[1] if p.after<times[-1]
                          else path[-1:])
            crossed = ids[intersections(points,p._targets[ids])]
            self.enter[crossed] = t
            self.used_J[crossed] = cost-self.start_J[crossed]
        assert not np.any((self.rx>=0) & (self.enter<0))

    def export(self, seed, arm):
        for i in range(N):
            a, b, c = (int(x[i]) for x in (self.born,self.enter,self.rx))
            yield dict(seed=seed, arm=arm, node=i, discovery=a if a>=0 else None,
                       enter=b if b>=0 else None, first_rx=c if c>=0 else None,
                       enter_delay=b-a if b>=0 else None, enter_J=self.used_J[i] if b>=0 else None,
                       delay=c-a if c>=0 else None, service_s=c*C["dt"] if c>=0 else None)


class Accuracy:
    """Read-only evaluation after each complete window, never used by Pilot."""
    def __init__(self, seed, arm, track):
        self.rows = [dict(seed=seed, track=track, arm=arm, node=i, replies=0, start_q=None,
                          start_t=None, error1=None, error2=None, error4=None, entropy2=None,
                          clean2=None, error_last=None, entropy_last=None, hit_queries=None,
                          hit_steps=None) for i in range(N)]

    def score(self, p, grid):
        for i in grid.logs:
            r = self.rows[i]
            if r["start_q"] is None:
                r.update(start_q=p.queries, start_t=p.steps)
            error = math.dist(grid.mean[i], p._targets[i])
            r.update(error_last=error, entropy_last=grid.entropy[i])
            if r["hit_steps"] is None and error<=C["hit_m"]:
                r.update(hit_steps=p.steps-r["start_t"], hit_queries=p.queries-r["start_q"]+1)
            if grid.count[i] > r["replies"]:
                k = r["replies"] = int(grid.count[i])
                if k in (1,2,4):
                    r[f"error{k}"] = error
                if k==2:
                    r.update(entropy2=grid.entropy[i], clean2=int(p.ack[i]==0))


def mission(seed, arm, identity, passive=METHODS):
    start = time.perf_counter()
    p = Dual()
    p.reset(seed=seed)
    if map_hashes(p._targets,p._required_s) != identity:
        raise ValueError("dev identity drift")
    ctrl, events = Pilot(arm), Events()
    score = Accuracy(seed, arm, "closed")
    shadow = {a:(GridFilter(None if a=="B" else int(a[1:])), Accuracy(seed,a,"fixed"))
              for a in passive} if arm=="F" else {}
    trace = dict(seed=seed, arm=arm, xy=p._targets.tolist(), demand=p._required_s.tolist(),
                 frames=[], ack=[])
    reward = cost = 0.
    walls = 0
    f = p.frame(arm)
    while True:
        u, mode, idx = ctrl.step(f)
        if f.packet is not None:
            if ctrl.grid is not None:
                score.score(p, ctrl.grid)
            for a,(grid, acc) in shadow.items():
                grid.update(p.frame(a).packet)
                acc.score(p, grid)
        if p.done:
            break
        if mode == "oracle":
            if arm!="O":
                raise AssertionError("oracle outside reference")
            u = fly(p._targets[idx]-f.xy)
        assert np.isfinite(u).all() and np.linalg.norm(u)*20<=17.000001
        _, value, _, _, info = p.step(u)
        assert info["shaping"]==0 and np.linalg.norm(p.vel)<=17.000001
        reward += value
        walls += int(info["hit_wall"])
        cost += info["step_energy_j"]
        events.score(p, cost)
        old = f.service[:,1]
        f = p.frame(arm)
        trace["frames"].append([*p.pos, *u, mode, idx, cost, value, list(p.packet.ids) if p.packet else None])
        for i in np.flatnonzero(f.service[:,1]>old):
            trace["ack"].append([p.steps,int(i),float(f.service[i,1])])
    assert p.done and p.steps<=C["steps"] and abs(p.spec.task_available_energy_j-p.remaining-info["total_energy_j"])<1e-6
    assert abs(p.rx_s-p.ack.sum())<1e-7 and np.isfinite([cost,reward,p.remaining]).all()
    win = int(info["success"])
    found, done = info["found_nodes"], info["collected_nodes"]
    assert done == int(np.sum(p.discovered & (p.left_s==0)))
    failure = ("success" if win else p.reason if p.reason!="timeout" else "not_found_all"
               if found<N else "incomplete_service" if done<N else "no_return")
    assert bool(win)==(done==N and math.hypot(*p.pos)<=20 and p.remaining>=0 and p.landing_energy_j>0)
    energy = info["total_energy_j"]/1000
    nodes = list(events.export(seed, arm))
    loc = score.rows if ctrl.grid is not None else []
    if loc:
        for r, l in zip(nodes,loc,strict=True):
            r.update(l)
    else:
        for r in nodes:
            r.update(dict.fromkeys(k for k in score.rows[0] if k not in r))
    row = dict(seed=seed, arm=arm, sigma=int(arm[1:]) if arm.startswith("R") else None,
               map_hash=identity[2], win=win, full=int(done==N),
               safe_return=int(math.hypot(*p.pos)<=20 and p.remaining>=0),
               reason=p.reason, failure=failure, found=found, done=done,
               steps=p.steps, elapsed_s=info["elapsed_s"], energy_kJ=energy,
               success_steps=p.steps if win else None, success_s=info["elapsed_s"] if win else None,
               success_kJ=energy if win else None, coverage_pct=100*p.covered_cells/400**2,
               distance_m=p.poll.distance_m, rx_s=p.rx_s, service_pct=100*p.rx_s/p._required_s.sum(),
               query_s=p.query_s, queries=p.queries, hover_s=p.hover_s, waits=ctrl.waits,
               walls=walls, d04=reward, step_J=cost, first_rx_s=min((r["service_s"] for r in nodes
               if r["service_s"] is not None),default=None), **node_metrics(nodes),
               M=None, entropy_M=None, matched_n=None, cpu_wall_s=time.perf_counter()-start)
    assert abs(reward_sum(row)-reward)<1e-7
    return row, nodes, loc+[r for _,acc in shadow.values() for r in acc.rows], trace


def matched(rows, loc):
    masks = []
    for r in rows:
        if r["arm"] in METHODS:
            sub = [a for a in loc if a["track"]=="fixed" and a["arm"]==r["arm"] and a["clean2"]==1]
            masks.append([a["node"] for a in sub])
            r.update(M=describe(a["error2"] for a in sub)["median"], matched_n=len(sub),
                     entropy_M=describe(a["entropy2"] for a in sub)["median"])
    assert all(m==masks[0] for m in masks)


def main(smoke):
    validate()
    torch.set_num_threads(1)
    started = time.perf_counter()
    print(datetime.now().astimezone().isoformat(), "smoke" if smoke else "full",
          platform.platform(), platform.python_version(), np.__version__,torch.__version__,
          "cpu threads",torch.get_num_threads(),flush=True)
    ids = identities()
    seeds = [C["first"]] if smoke else list(range(C["first"],C["last"]+1))
    arms = C["smoke"] if smoke else C["arms"]
    rows, nodes, loc = [], [], []
    from contextlib import nullcontext
    with (nullcontext() if smoke else gzip.open(OUT/"runs.jsonl.gz","xt",encoding="utf8")) as sink:
        for seed in seeds:
            batch, geo = [], []
            for arm in arms:
                row, events, stats, trace = mission(seed,arm,ids[seed],("B","R5") if smoke else METHODS)
                batch.append(row)
                geo.extend(stats)
                nodes.extend(events)
                if sink:
                    sink.write(json.dumps(trace,allow_nan=False,separators=(",",":"))+"\n")
            matched(batch,geo)
            rows.extend(batch)
            loc.extend(geo)
            print(seed,len(rows),sum(r["steps"] for r in rows),
                  round(time.perf_counter()-started,3),"s",flush=True)
            if time.perf_counter()-started>C["budget_s"]:
                raise TimeoutError("budget")
    if not smoke:
        tables = summarize(rows)
        for name, data in {"pairs.csv":rows,"nodes.csv":nodes,"localization.csv":loc,**tables}.items():
            save(name,data)
        for g in tables["gates.csv"]:
            print(g)
    print(datetime.now().astimezone().isoformat(),"completed",len(rows),"episodes",
          len(nodes),"nodes",len(loc),"filter rows","wall_s",time.perf_counter()-started,
          "process_s",time.process_time(),"peak_rss_bytes_mac",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--smoke", action="store_true")
    opts.add_argument("--full", action="store_true")
    main(parser.parse_args().smoke)
