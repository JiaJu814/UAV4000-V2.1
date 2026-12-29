"""E139 offline audit. The single-step probes use live controllers."""
from collections import Counter
from math import sqrt
from statistics import mean, stdev

import numpy as np
from v22_fog.maps import map_hashes
from .precheck139 import (OUT, PREV, SPLITS, GROUPS, REF, NEW, check_freeze,
                          read, save, sweep)
from .replay139 import traces
from .stop102 import route
from .test_precheck139 import probe


def audit():
    check_freeze()
    rows = read(OUT/"pairs.csv")
    index = {(r["split"], r["seed"], r["group"]): r for r in rows}
    assert len(rows) == 1078
    assert set(index) == {(s, str(i), g) for s, ids in SPLITS.items() for i in ids for g in GROUPS}
    archived = [r for r in read(PREV/"pairs.csv") if r["group"] in REF]
    assert len(archived) == 380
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
        if g not in REF:
            assert not yaw and float(r["deviation_m"]) < .003
            assert int(r["max_leg_stops"]) <= 4 and int(r["holds"]) <= 40
        if direct:
            assert int(r["slack"]) >= 0 and float(r["reserve_j"]) > 0
            delta = direct-int(r["public_step"])
            assert delta >= 2 if g in ("P2+", "L0", "F") else delta == 0
        if g not in REF:
            assert not (direct and (int(r["short_lock"]) or int(r["risk_lock"])))
            assert int(r["source"] == "live") == 1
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
            entry.update(short=total("short_lock"), risk=total("risk_lock"),
                         locks=total("short_lock")+total("risk_lock"),
                         filtered=total("filtered"), exhausted=total("exhausted"),
                         discarded=total("discarded"))
            summary.append(entry)
            for i,r in zip(ids,b):
                ref = index[s,str(i),"B"]
                pairs.append(dict(split=s,seed=i,group=g,**{k:float(r[k])-float(ref[k])
                                  for k in ("win","done","elapsed_s","energy_kJ","holds","lost_s")}))
    save("summary.csv",summary)
    save("vs_B.csv",pairs)
    by = {(r["split"],r["group"]):r for r in summary}
    for r in read(PREV/"summary.csv"):
        if r["group"] in REF and r["split"] != "fixture":
            entry = by[r["split"], r["group"]]
            assert all(str(entry[k]) == v for k, v in r.items())
    print("E138 paired rows and primary summaries identical", len(archived), 12)
    contrasts = []
    for s, ids in SPLITS.items():
        for g, ref in (("L0","LX"), ("P2+","L1"), ("L1","LX"), ("P2+","L0"),
                       ("L2","LX"), ("F","P2+"), ("C3","C2"), ("P3","L2"),
                       ("P3","P2+"), ("P3","P0+"), ("P3","B")):
            for metric in ("win","elapsed_s","energy_kJ"):
                diff = {i:float(index[s,str(i),g][metric])-float(index[s,str(i),ref][metric])
                        for i in ids}
                sense = 1 if metric == "win" else -1
                worst = min(ids, key=lambda i: sense*diff[i])
                contrasts.append(dict(split=s, group=g, ref=ref, metric=metric,
                                      delta=mean(diff.values()), better=sum(sense*v>0 for v in diff.values()),
                                      tie=sum(v==0 for v in diff.values()), worse=sum(sense*v<0 for v in diff.values()),
                                      worst=worst, worst_delta=diff[worst]))
    save("contrasts.csv", contrasts)
    b, c, p = [by["dev", g] for g in ("B", "C3", "P3")]
    checks = [("C3 开发成功", c["win"], "=", 50),
              ("C3 原压力成功", by["old","C3"]["win"], "=", 20),
              ("C3 随机净增", by["random","C3"]["win"]-by["random","B"]["win"], "≥", 4),
              ("C3 开发增耗 %", 100*(c["energy_kJ"]/b["energy_kJ"]-1), "≤", 1),
              ("P3 开发均耗 kJ", p["energy_kJ"], "≤", b["energy_kJ"]),
              ("P3 开发均时 s", p["elapsed_s"], "≤", b["elapsed_s"])]
    old_ce5 = next(r for r in read(PREV/"pairs.csv") if r["seed"]=="CE5" and r["group"]=="B+直返")
    for name in SPLITS["fixture"][:5]:
        ok = 0
        for g in NEW:
            r = index["fixture", name, g]
            passed = r["win"] == "1"
            if name == "CE1":
                passed &= int(r["yaw_steps"]) == 0
            elif name in ("CE2", "CE2T"):
                passed &= int(r["max_leg_stops"]) >= (2 if name == "CE2" else 3)
            elif name == "CE5":
                passed &= (old_ce5["public_win"], old_ce5["win"], r["direct"]) == ("1", "0", "0")
                passed &= int(r["mismatch_steps"]) > 0
            ok += passed
        checks.append((name+" 严格成功及附加条件", ok, "=", 2))
    path = sweep()
    states = [probe(path, g, case) for case in ("NE4", "R4") for g in GROUPS[2:]]
    save("probes.csv", states)
    slow = [r for r in states if r["case"] == "R4" and r["group"] in NEW]
    checks.append(("R4 限速组数", sum(r["speed_mps"] <= 15 for r in slow), "=", 2))
    for s, g in (("random", "C3"), ("dev", "P3"), ("old", "P3"), ("random", "P3")):
        checks.append((g+" "+s+" 严格成功", by[s, g]["win"], "=", len(SPLITS[s])))
    for name in ("NE1", "NE2", "NE3"):
        old = index["fixture", name, "P2+"]
        if name == "NE3":
            reproduced = all((r["win"], r["max_leg_stops"], r["done"]) == ("0","4","15")
                             for r in (old, index["fixture", name, "C2"]))
        else:
            reproduced = (old["win"], old["public_win"], old["done"]) == ("0","1","19")
            reproduced &= abs(float(old["lost_s"])-5e-8) < 1e-11
        count = sum(reproduced and index["fixture", name, g]["win"]=="1" for g in NEW)
        checks.append((name+" 复现且新组严格成功", count, "=", 2))
    limits = [r for r in states if r["case"]=="NE4"]
    reproduced = all(r["mode"]=="brake" and r["stops"]==r["pause"]==1
                     for r in limits if r["group"] in ("C2", "P2+"))
    checks.append(("NE4 复现且新组不重停", sum(reproduced and r["mode"]!="brake" and
                   r["stops"]==r["pause"]==0 for r in limits if r["group"] in NEW), "=", 2))
    checks.append(("R5 slow 不推进 j", sum(r["mode"]=="slow" and r["j0"]==r["j1"]
                                         for r in slow), "=", 2))
    assert len(checks) == 21
    gates = []
    for name, value, op, target in checks:
        ok = {"=": value == target, "≥": value >= target, "≤": value <= target}[op]
        gates.append(dict(name=name, value=value, op=op, target=target, result="PASS" if ok else "FAIL"))
        print(gates[-1])
    save("gates.csv", gates)
    print("failure", Counter((r["reason"], r["failure"]) for r in rows))


if __name__ == "__main__":
    audit()
