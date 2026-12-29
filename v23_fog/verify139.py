"""Read-only numeric cross-checks, including first detection and age from stored actions."""
from collections import defaultdict
from math import isclose
from statistics import fmean

import numpy as np
from uav_cont.geometry import trajectory
from v22_fog.polling import PollingState, in_lens
from .precheck139 import OUT, read, check_freeze
from .replay139 import traces


def contacts(t, stop):
    xy, d = np.array(t["xy"]), np.array(t["demand"])
    x, v = np.zeros(2), np.zeros(2)
    poll = PollingState()
    first, matched = {}, {}
    events = defaultdict(list)
    for step, node, left in t["events"]:
        events[step].append((node, left))
    for step, u in enumerate(t["actions"][:stop], 1):
        times, path, v, _ = trajectory(x, v, u)
        x = path[-1]
        if len(first) < 20:
            w = poll.advance(times, path)
            if w and w.q_end is not None:
                for i in np.flatnonzero(in_lens(xy, w.q_start, w.q_end, 600.)):
                    first.setdefault(int(i), step)
        for i, left in events[step]:
            if np.float32(d[i]-left) == np.float32(d[i]):
                matched.setdefault(i, (step, step-first[i]+1, left, round(float(np.linalg.norm(v)), 3)))
    assert len(matched) == 20 and max(m[0] for m in matched.values()) == stop
    return {i+1: m for i,m in matched.items() if stop-m[0]<15}


def main():
    check_freeze()
    rows = read(OUT/"pairs.csv")
    pairs = {(r["seed"], r["group"]):r for r in rows}
    assert len(pairs)==len(rows)==1078
    summary = read(OUT/"summary.csv")
    assert len(summary)==44
    for a in summary:
        b = [r for r in rows if (r["split"], r["group"])==(a["split"], a["group"])]
        assert len(b)==int(a["n"])
        for key in ("win", "full", "mismatch_steps", "direct", "locks"):
            def number(r):
                if key=="direct":
                    return int(r["direct"])>0
                if key=="locks":
                    return int(r["risk_lock"] or 0)+int(r["short_lock"] or 0)
                return int(r[key])
            assert sum(map(number,b))==int(a["mismatch" if key=="mismatch_steps" else key])
        for key in ("energy_kJ", "elapsed_s"):
            assert isclose(fmean(float(r[key]) for r in b), float(a[key]), rel_tol=1e-14)
    print("1078 keys, 44 independent aggregate matches")
    for g, h in (("F","P2+"),("C3","C2"),("P3","L2")):
        delta = [i for i,k in pairs if k==g and any(pairs[i,g][m]!=pairs[i,h][m]
                 for m in ("steps","energy_kJ","win","done","rx_s","mismatch_steps"))]
        print(g, h, "changed missions", delta)
    for name in ("23049","137005","23041","137012"):
        for ref in ("P0+","P2+"):
            print(name,"P3 minus",ref,"s, kJ",*[float(pairs[name,"P3"][m])-float(pairs[name,ref][m])
                                                 for m in ("elapsed_s","energy_kJ")])
    for g in ("P2+", "P3"):
        for s in ("dev","old","random","fixture"):
            locked = [r for r in rows if r["group"]==g and r["split"]==s and
                      (r["risk_lock"]=="1" or r["short_lock"]=="1")]
            print(g,s,"locked",len(locked),"already strictly full",
                  sum(r["public_step"]==r["strict_step"] for r in locked))
    print("node (1-based): (first same bin, inclusive age, remaining seconds, speed m/s)")
    for _,i,g,t in traces():
        if g in ("P2+", "P3") and i in ("NE1","NE2","CE5","23049","137005","23041","137012"):
            print(i,g,contacts(t,int(pairs[i,g]["public_step"])))


if __name__ == "__main__":
    main()
