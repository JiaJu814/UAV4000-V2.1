"""File self-consistency, E137 cross-check and E138 decision gates."""
import gzip
import json
from collections import Counter
from math import sqrt
from statistics import mean, stdev

import numpy as np
from v22_fog.maps import map_hashes
from .audit137 import traces as old_traces
from .precheck138 import (OUT, OLD, SPLITS, MAIN, GROUPS, NEW, check_freeze,
                          read, save, sweep)
from .stop102 import route
from .test_precheck138 import acceleration


def traces():
    for s, i, g, t in old_traces():
        if g in GROUPS:
            yield s, str(i), g, t
    with gzip.open(OUT/"runs.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            s, i, g, t = json.loads(line)
            yield s, str(i), g, t


def audit():
    check_freeze()
    rows = read(OUT/"pairs.csv")
    index = {(r["split"], r["seed"], r["group"]): r for r in rows}
    assert len(rows) == 665
    assert set(index) == {(s, str(i), g) for s, ids in SPLITS.items() for i in ids for g in GROUPS}
    archived = [r for r in read(OLD/"pairs.csv") if r["group"] in GROUPS]
    assert len(archived) == 450
    for r in archived:
        item = index[r["split"], r["seed"], r["group"]]
        assert all(item[k] == v for k, v in r.items())
    geometry = []
    seen = set()
    for s,i,g,t in traces():
        key = s,i,g
        assert key not in seen
        seen.add(key)
        r = index[key]
        assert map_hashes(t["xy"],t["demand"]).combined == r["map_hash"] == index[s,str(i),"B"]["map_hash"]
        x = np.array(t["pos"])
        n = int(r["steps"])
        assert len(x)-1 == len(t["modes"]) == len(t["actions"]) == n <= 600
        assert abs(np.linalg.norm(x[-1])-float(r["radius"])) < 1e-5
        assert np.max(np.linalg.norm(np.diff(x,axis=0),axis=1)) <= 42.501
        assert np.isfinite(t["actions"]).all() and np.max(np.linalg.norm(t["actions"],axis=1)) <= .85001
        left = np.array(t["demand"])
        for step,node,balance in t["events"]:
            assert 1 <= step <= n and 0 <= balance < left[node]
            left[node] = balance
        assert int((left==0).sum()) == int(r["done"]) and abs(left.sum()-float(r["lost_s"])) < 1e-8
        assert abs(float(r["left_kJ"])+float(r["energy_kJ"])-221.76) < 1e-8
        assert int(r["win"]) == int(int(r["done"])==20 and float(r["radius"])<=20
                                     and float(r["left_kJ"])>=0 and r["reason"]=="success")
        yaw = [j for j,m in enumerate(t["modes"]) if m=="yaw"]
        peak = error = 0.
        assert len(yaw)%4 == 0
        for j in yaw[::4]:
            assert t["modes"][j:j+4] == ["yaw"]*4
            peak = max(peak,np.linalg.norm(x[j+2]-x[j]))
            error = max(error,np.linalg.norm(x[j+4]-x[j]))
            assert abs(peak-10)<.001 and error<.001
        for at,speed,distance,*_ in t["brakes"]:
            assert abs(distance-speed**2/4) < 1e-5
        direct = int(r["direct"])
        if g in NEW:
            assert not yaw and float(r["deviation_m"]) < .003
            assert int(r["max_leg_stops"]) <= 4 and int(r["holds"]) <= 40
        if direct:
            assert int(r["slack"]) >= 0 and float(r["reserve_j"]) > 0
            delta = direct-int(r["public_step"])
            assert delta >= 2 if g == "P2+" else delta == 0
        if s == "fixture":
            done_at = {k:j for j,k,b in t["events"] if b == 0}
            halves = [max((done_at[k] for k in ids), default=0) if all(k in done_at for k in ids) else None
                      for ids in (range(10), range(10,20))]
            print(i,g,"brakes",t["brakes"],"first10/last10 complete",halves)
            if i == "CE1":
                received = Counter()
                rem = t["demand"].copy()
                for j,k,b in t["events"]:
                    received[j] += rem[k]-b
                    rem[k] = b
                print("CE1 rx steps 189-192",g,[received[j] for j in range(189,193)])
        corners = [np.min(np.linalg.norm(x-c,axis=1)) for c in route()[1:-1]]
        complete = max(corners) <= .003
        if not direct and r["win"] == "1":
            assert complete, key
        geometry.append(dict(split=s,seed=i,group=g,through_all_corners=int(complete),
                             yaw_peak_m=peak,rejoin_error_m=error,brakes=len(t["brakes"]),
                             brake_max_m=max((b[2] for b in t["brakes"]),default=0),
                             eligible=sum(b[3] for b in t["brakes"])))
    assert seen == set(index)
    save("geometry.csv", geometry)
    print("verified",len(seen),"steps",sum(int(r["steps"]) for r in rows),
          "full skeleton",sum(r["through_all_corners"] for r in geometry),
          "max rejoin",max(r["rejoin_error_m"] for r in geometry),
          "new conditional coverage m",sqrt(500**2+150**2)+.003+50+8.5)
    print("braking", sum(r["brakes"] for r in geometry),max(r["brake_max_m"] for r in geometry),
          "eligible",sum(r["eligible"] for r in geometry))
    summary, pairs = [], []
    for s,ids in SPLITS.items():
        for g in GROUPS:
            b = [index[s,str(i),g] for i in ids]
            def vals(k):
                return [float(r[k]) for r in b if r[k] != ""]
            def total(k):
                return int(sum(vals(k)))
            def avg(k):
                return mean(vals(k)) if vals(k) else None
            energy = sum(vals("energy_kJ"))
            worst = max(b,key=lambda r:float(r["energy_kJ"]))
            entry = dict(split=s, group=g, n=len(b), win=total("win"), full=total("full"),
                         node_pct=100*total("done")/(20*len(b)), service_pct=avg("service"),
                         delivered_per_MJ=20000*total("win")/energy,
                         approach_mps=sum(vals("approach_m"))/sum(vals("approach_s")) if sum(vals("approach_s")) else None,
                         found=avg("found"),done=avg("done"),first_s=avg("first_s"),first_n=len(vals("first_s")),
                         steps=avg("steps"),elapsed_s=avg("elapsed_s"),energy_kJ=avg("energy_kJ"),
                         sd_s=stdev(vals("elapsed_s")),sd_kJ=stdev(vals("energy_kJ")),
                         left_min=min(vals("left_kJ")),worst=worst["seed"],max_steps=max(vals("steps")),
                         holds=total("holds"),idle=total("idle"),walls=total("walls"),radius=avg("radius"),
                         speed_max=max(vals("speed")), slow=total("slow_steps"), brake=total("brake_n"),
                         yaw=total("yaw_steps"),exit=total("brake_exits"),direct=sum(v>0 for v in vals("direct")),
                         mismatch=total("mismatch_steps"),public_win=total("public_win"),
                         timeouts=sum(r["reason"]=="timeout" for r in b),
                         failures=" ".join(r["seed"] for r in b if r["win"]=="0"))
            summary.append(entry)
            for i,r in zip(ids,b):
                ref = index[s,str(i),"B"]
                pairs.append(dict(split=s,seed=i,group=g,**{k:float(r[k])-float(ref[k])
                                  for k in ("win","done","elapsed_s","energy_kJ","holds","lost_s")}))
    save("summary.csv",summary)
    save("vs_B.csv",pairs)
    by = {(r["split"],r["group"]):r for r in summary}
    for r in read(OLD/"summary.csv"):
        if r["group"] in GROUPS:
            entry = by[r["split"], r["group"]]
            assert all(str(entry[k]) == v for k, v in r.items())
    print("E137 paired rows and summaries identical", len(archived), 15)
    b, c, p = [by["dev", g] for g in ("B", "C2", "P2+")]
    checks = [("C2 开发成功", c["win"], "=", 50),
              ("C2 原压力成功", by["old","C2"]["win"], "=", 20),
              ("C2 随机净增", by["random","C2"]["win"]-by["random","B"]["win"], "≥", 4),
              ("C2 开发增耗 %", 100*(c["energy_kJ"]/b["energy_kJ"]-1), "≤", 1),
              ("P2+ 开发均耗 kJ", p["energy_kJ"], "≤", b["energy_kJ"]),
              ("P2+ 开发均时 s", p["elapsed_s"], "≤", b["elapsed_s"])]
    for name in SPLITS["fixture"]:
        ok = 0
        for g in NEW:
            r = index["fixture", name, g]
            passed = r["win"] == "1"
            if name == "CE1":
                passed &= int(r["yaw_steps"]) == 0
            elif name in ("CE2", "CE2T"):
                passed &= int(r["max_leg_stops"]) >= (2 if name == "CE2" else 3)
            elif name == "CE5":
                old = index["fixture", name, "B+直返"]
                passed &= (old["public_win"], old["win"], r["direct"]) == ("1", "0", "0")
                passed &= int(r["mismatch_steps"]) > 0
            ok += passed
        checks.append((name+" 严格成功及附加条件", ok, "=", 2))
    path = sweep()
    speeds = [dict(group=g, speed_mps=acceleration(path, g)[0]) for g in ("C", "P0+", *NEW)]
    save("acceleration.csv", speeds)
    checks.append(("R4 限速组数", sum(r["speed_mps"] <= 15 for r in speeds if r["group"] in NEW), "=", 2))
    gates = []
    for name, value, op, target in checks:
        ok = {"=": value == target, "≥": value >= target, "≤": value <= target}[op]
        gates.append(dict(name=name, value=value, op=op, target=target, result="PASS" if ok else "FAIL"))
        print(gates[-1])
    save("gates.csv", gates)
    print("failure", Counter((r["reason"], r["failure"]) for r in rows))


if __name__ == "__main__":
    audit()
