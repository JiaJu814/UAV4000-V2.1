"""Read-only E142 checks, including reconstruction of public controls from trace."""
from collections import defaultdict
import gzip
import json
import math
import time

import numpy as np
from uav_cont.geometry import trajectory
from v22_fog.polling import PollingState, in_lens, subpath
from v22_fog.maps import map_hashes
from .d11 import C, OUT, N, Pilot, Frame, Packet
from .d11_stats import read, METHODS
from .d11_run import validate, identities, reward_sum


def check(x, y):
    assert math.isclose(float(x),float(y),abs_tol=1e-6,rel_tol=1e-10), (x,y)


def replay(raw, row, nodes):
    arm, seed = raw["arm"], raw["seed"]
    xy, need = np.array(raw["xy"]), np.array(raw["demand"])
    assert map_hashes(xy,need).combined==row["map_hash"]
    assert len(raw["frames"])==int(row["steps"])
    rng = np.random.default_rng([seed,2302])
    service = np.zeros((20,2),np.float32)
    changes = defaultdict(list)
    for t,i,val in raw["ack"]:
        changes[t].append((i,val))
    pos, vel, packet = np.zeros(2), np.zeros(2), None
    poll, ctrl = PollingState(), Pilot(arm)
    birth, rx, entry, spent = {}, {}, {}, {}
    reward = 0.
    for step,(x,y,a,b,mode,node,cost,value,ids) in enumerate(raw["frames"],1):
        public = Frame(step-1,tuple(pos.astype(np.float32)),service.copy(),packet)
        u,m,k = ctrl.step(public)
        assert (m,k)==(mode,node)
        if arm!="O" or mode!="oracle":
            assert tuple(u)==(a,b)
        else:
            delta = xy[k]-public.xy
            assert np.linalg.norm(delta/np.linalg.norm(delta)*.85-[a,b])<1e-10
        assert mode!="return" or ctrl.leg==8
        times,path,vel,_ = trajectory(pos,vel,[a,b])
        pos = path[-1]
        assert math.dist(pos,(x,y))<1e-8
        window = poll.advance(times,path)
        packet = None
        if window is not None and window.q_end is not None:
            start, end = window.q_start,window.q_end
            assert ids==np.flatnonzero(in_lens(xy,start,end,600)).tolist()
            z = rng.standard_normal(20)
            levels = None
            if arm.startswith("R"):
                level = -40-20*np.log10(np.maximum(1.,np.linalg.norm(xy[ids]-end,axis=1)))+int(arm[1:])*z[ids]
                levels = tuple(map(float,level.astype(np.float32)))
            packet = Packet(tuple(start),tuple(end),tuple(ids),levels)
            for i in ids:
                birth.setdefault(i,step)
                service[i,0] = need[i]
            if len(birth)==20:
                poll.next_trigger_m = math.inf
        else:
            assert ids is None
        for i,val in changes[step]:
            rx.setdefault(i,step)
            assert service[i,1] < val <= service[i,0]
            service[i,1] = val
        for i in birth.keys()-entry.keys():
            p = path
            if birth[i]==step:
                p = subpath(times,path,window.end_s,times[-1])[1]
            d = np.diff(p,axis=0)
            v = xy[i]-p[:-1]
            f = np.clip(np.einsum("ij,ij->i",v,d)/np.maximum(1e-20,(d*d).sum(1)),0,1)
            if np.min(np.linalg.norm(v-f[:,None]*d,axis=1))<=300+1e-9:
                entry[i] = step
                spent[i] = cost-raw["frames"][birth[i]-1][6]
        reward += value
    check(reward,row["d04"])
    check(poll.distance_m,row["distance_m"])
    check(cost,row["step_J"])
    check(cost+759.8684+1013.1579*int(row["win"]),1000*float(row["energy_kJ"]))
    check(reward_sum({k:float(row[k]) for k in ("done","step_J","walls","win","rx_s","steps","coverage_pct","found")}),reward)
    assert len(nodes)==20 and len(birth)==int(row["found"])
    for i,r in enumerate(nodes):
        assert int(r["node"])==i
        for key,index in (("discovery",birth),("first_rx",rx),("enter",entry)):
            assert str(index.get(i,""))==r[key]
        if i in spent:
            check(spent[i],r["enter_J"])
    check(sum(min(40,rx[i]-birth[i]) if i in rx else 40 for i in range(20))/20,row["L"])


def main():
    start = time.perf_counter()
    validate()
    groups = defaultdict(list)
    for r in read(OUT/"nodes.csv"):
        groups[int(r["seed"]),r["arm"]].append(r)
    fixed = defaultdict(list)
    loc = read(OUT/"localization.csv")
    assert len(loc)==8000
    for r in loc:
        if r["track"]=="fixed" and r["clean2"]=="1":
            fixed[int(r["seed"]),r["arm"]].append(r)
    rows = read(OUT/"pairs.csv")
    assert len(rows)==300 and len(groups)==300
    hashes = identities()
    seen = set()
    steps = 0
    with gzip.open(OUT/"runs.jsonl.gz","rt") as f:
        for r,raw in zip(rows,map(json.loads,f),strict=True):
            key = int(r["seed"]),r["arm"]
            assert key==(raw["seed"],raw["arm"]) and key not in seen
            assert r["map_hash"]==hashes[key[0]][2]
            if key[1] in METHODS:
                sub = fixed[key]
                assert len(sub)==int(r["matched_n"])
                assert [s["node"] for s in sub]==[s["node"] for s in fixed[key[0],"B"]]
                check(np.median([float(s["error2"]) for s in sub]),r["M"])
            replay(raw,r,groups[key])
            seen.add(key)
            steps += int(r["steps"])
            if len(seen)%60==0:
                print("replayed",len(seen),steps,flush=True)
    assert seen=={(seed,a) for seed in hashes for a in C["arms"]}
    print("PASS",steps,"frames | map identity, public action replay, geometry, ACK, L, M, D04, energy, P1",
          round(time.perf_counter()-start,3),"s")


if __name__=="__main__":
    main()
