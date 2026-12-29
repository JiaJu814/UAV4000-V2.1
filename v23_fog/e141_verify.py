"""Post-run verification from persisted tables, without simulator calls."""
import csv
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

D = Path("experiments/V2.3/E141_hold")


def read(name):
    with (D/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    pairs = read("pairs.csv")
    jobs = {(r["split"],r["seed"],r["arm"]):r for r in pairs}
    assert len(jobs)==len(pairs)==2208 and sum(int(r["steps"]) for r in pairs)==1263476
    manifest = {(r["split"],r["seed"]):r["combined"] for r in read("maps.csv")}
    assert len(set(manifest.values()))==138
    assert all(manifest[s,i]==r["map_hash"] for (s,i,_),r in jobs.items())
    assert all(r["direct"]==r["violations"]=="0" for r in pairs)
    count = Counter()
    with gzip.open(D/"observations.jsonl.gz","rt") as a, gzip.open(D/"runs.jsonl.gz","rt") as b:
        for obs,packet in zip(map(json.loads,a),map(json.loads,b),strict=True):
            s,i,snap = obs["split"],str(obs["seed"]),obs["features"]
            assert (s,i)==(packet["split"],str(packet["seed"]))
            traces = packet["traces"]
            assert len(traces)==16 and traces["C3"]==traces["A0"]
            assert jobs[s,i,"C3"]["trace_sha256"]==jobs[s,i,"A0"]["trace_sha256"]
            for arm,trace in traces.items():
                r = jobs[s,i,arm]
                assert len(trace)==int(r["steps"]) and abs(trace[-1][-1]-float(r["rx_s"]))<1e-8
                count["traces"]+=1
            t = next((j for j,v in enumerate(traces["C3"]) if v[0]=="hold"),None)
            if t is None:
                assert snap is None and all(v==traces["C3"] for v in traces.values())
                count["no decision"]+=1
                continue
            assert t==int(jobs[s,i,"A0"]["decision"])
            assert all(x[:t]==traces["C3"][:t] for x in traces.values())
            assert set(snap)=={"S0","S1","R"}
            s0,s1,full = snap["S0"],snap["S1"],snap["R"]
            assert set(s0)=={"own","service","delta_ack"}
            assert set(s1)==set(s0)|{"radio"} and set(full)==set(s1)|{"delta_dbm"}
            assert all(s0[k]==s1[k]==full[k] for k in s0)
            assert s0["own"][5]==t*2.5 and np.linalg.norm(s0["own"][2:4])<=1e-6
            assert abs(sum(s0["delta_ack"])-(traces["C3"][t-1][3]-traces["C3"][t-2][3]))<1e-5
            assert sum(s0["delta_ack"])>0
            radio = np.array(full["radio"])
            assert radio.shape==(20,4,5) and (radio[:,:,3]>=0).all()
            assert np.allclose(full["delta_dbm"],-np.diff(radio[:,:,0])*radio[:,1:,4])
            radio[:,:,0] = 0
            assert np.array_equal(radio,s1["radio"])
            count["decisions"]+=1
    print(count)
    assert count["traces"]==2208
    ns = [i for s,i in manifest if s=="new"]
    assert len(ns)==40
    arms = ["A0","A1","A2","A3","A4"]
    def scores(i, subset):
        return {a:float(jobs["new",i,a]["return_d04"]) for a in subset if jobs["new",i,a]["win"]=="1"}
    def bounds(ids, subset):
        rows = [scores(i,subset) for i in ids]
        feasible = set.intersection(*(set(r) for r in rows))
        fixed = max(feasible,key=lambda a:mean(r[a] for r in rows))
        return fixed,mean(max(r.values())-r[fixed] for r in rows)
    wins = Counter()
    effective = 0
    for i in ns:
        r = scores(i,arms)
        effective += len(r)<5 or max(r.values())-min(r.values())>=.2
        top = [a for a,v in r.items() if max(r.values())-v<=1e-9]
        if len(top)==1:
            wins.update(top)
    print("effective",effective,"unique",wins,"fixed/gain",bounds(ns,arms))
    assert effective==36 and wins==Counter(A0=1,A2=1,A3=2,A4=29)
    for row in read("jackknife.csv"):
        if row["family"]=="primary":
            fixed, gain = bounds([i for i in ns if i!=row["omitted"]],arms)
            assert row["fixed"]==fixed and abs(float(row["gain"])-gain)<1e-9
    print("primary + 40 delete-one checks OK")
    print("supplement: all arms pooled (not gate)",bounds(ns,sorted({r["arm"] for r in pairs})))
    print("failure reasons",Counter((r["reason"],r["failure"]) for r in pairs if r["win"]=="0"))
    print("public mismatch steps",sum(int(r["mismatch_steps"]) for r in pairs))
    print("PASS")


if __name__=="__main__":
    main()
