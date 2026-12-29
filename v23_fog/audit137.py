"""Independent checks and paired statistics from E137 files. No environment steps."""
import gzip
import json
from collections import Counter
from hashlib import sha256
from math import sqrt
from statistics import mean, stdev

import numpy as np

from .precheck137 import (OUT, SPLITS, GROUPS, check_freeze, compare, map_hashes,
                          random_layout, read, route, save)


def traces():
    for part in ("legacy","rest"):
        with gzip.open(OUT/f"{part}.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                yield json.loads(line)


def audit():
    check_freeze()
    rows = read(OUT/"pairs.csv")
    assert len(rows) == 540
    index = {(r["split"],int(r["seed"]),r["group"]):r for r in rows}
    assert set(index) == {(s,i,g) for s,ids in SPLITS.items() for i in ids for g in GROUPS}
    checks = compare(rows)
    print("reference",len(checks),sum(c["exact_fields"] for c in checks),
          "unequal vs archive",sum(c["archive_diff"] for c in checks))
    if (OUT/"first_attempt.jsonl.gz").exists():
        print("initial and legacy traces identical",
              gzip.open(OUT/"first_attempt.jsonl.gz").read()==gzip.open(OUT/"legacy.jsonl.gz").read())
    manifest = read(OUT/"scenes.csv")
    assert len(manifest) == 400
    for i in SPLITS["random"]:
        xy,need,meta = random_layout(i)
        selected = [r for r in manifest if int(r["seed"]) == i]
        assert map_hashes(xy,need).combined == index["random",i,"A"]["map_hash"]
        assert np.array_equal(xy, np.array([[r["x"],r["y"]] for r in selected],float))
        assert np.array_equal(need, np.array([r["demand_s"] for r in selected],float))
    geometry = []
    seen = set()
    for s,i,g,t in traces():
        key = s,i,g
        assert key not in seen
        seen.add(key)
        r = index[key]
        assert map_hashes(t["xy"],t["demand"]).combined == r["map_hash"] == index[s,i,"A"]["map_hash"]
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
        if direct:
            assert direct == int(r["public_step"]) and int(r["slack"]) >= 0 and float(r["reserve_j"]) > 0
        corners = [np.min(np.linalg.norm(x-c,axis=1)) for c in route()[1:-1]]
        complete = max(corners) <= .003
        if not direct:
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
          "upper m",sqrt(500**2+150**2)+10+.003+50+8.5)
    print("braking", sum(r["brakes"] for r in geometry),max(r["brake_max_m"] for r in geometry),
          "eligible",sum(r["eligible"] for r in geometry))
    summary, pairs = [], []
    for s,ids in SPLITS.items():
        for g in GROUPS:
            b = [index[s,i,g] for i in ids]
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
                ref = index[s,i,"B"]
                pairs.append(dict(split=s,seed=i,group=g,**{k:float(r[k])-float(ref[k])
                                  for k in ("win","done","elapsed_s","energy_kJ","holds","lost_s")}))
    save("summary.csv",summary)
    save("vs_B.csv",pairs)
    by = {(r["split"],r["group"]):r for r in summary}
    b,c,p = [by["dev",g] for g in ("B","C","P0+")]
    checks = [("C 开发成功",c["win"],"=",50),("C 原压力成功",by["old","C"]["win"],"=",20),
              ("C 随机净增",by["random","C"]["win"]-by["random","B"]["win"],"≥",4),
              ("C 开发增耗 %",100*(c["energy_kJ"]/b["energy_kJ"]-1),"≤",1),
              ("P0+ 开发均耗 kJ",p["energy_kJ"],"≤",b["energy_kJ"]),
              ("P0+ 开发均时 s",p["elapsed_s"],"≤",b["elapsed_s"])]
    gates = []
    for name,value,op,target in checks:
        ok = {"=":value==target,"≥":value>=target,"≤":value<=target}[op]
        gates.append(dict(name=name,value=value,op=op,target=target,result="PASS" if ok else "FAIL"))
        print(gates[-1])
    save("gates.csv",gates)
    print("预检通过" if all(r["result"]=="PASS" for r in gates) else "预检未通过/回退 B")
    print("failure",Counter((r["reason"],r["failure"]) for r in rows))
    for g in GROUPS:
        for k in ("elapsed_s","energy_kJ"):
            v = [r[k] for r in pairs if r["group"]==g and r["split"]=="dev"]
            print(g,k,mean(v),min(v),max(v),sum(x<0 for x in v),v.count(0),sum(x>0 for x in v))


if __name__ == "__main__":
    audit()
