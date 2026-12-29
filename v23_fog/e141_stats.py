"""Map-paired comparisons, conditional oracle and delete-one sensitivities."""
import csv
from collections import Counter
from statistics import mean, stdev

import numpy as np

from .e141 import ARMS, FAMILIES, PRIMARY
from .e141_maps import CFG, OPEN, OUT

G = CFG["gates"]


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def classify(group, arms):
    legal = [a for a in arms if group[a]["win"] and not group[a]["violations"]]
    values = {a: group[a]["return_d04"] for a in legal}
    best = max(values.values(), default=None)
    top = [a for a in legal if best-values[a] <= G["tie"]]
    gap = (best-sorted(values.values())[-2]) if len(values)>1 else None
    effective = bool(legal) and (len(legal)<len(arms) or best-min(values.values()) >= G["range"])
    return dict(best=best, top=" ".join(top), unique=top[0] if len(top)==1 else "",
                gap=gap, effective=int(effective))


def oracle(groups, arms):
    scored = [(g, classify(g, arms)) for g in groups]
    valid = [(g,r) for g,r in scored if g["C3"]["win"]]
    safe = [a for a in arms if valid and all(g[a]["win"] and not g[a]["violations"] for g,_ in valid)]
    fixed = max(safe, key=lambda a: sum(g[a]["return_d04"] for g,_ in valid), default=None)
    gains = [r["best"]-g[fixed]["return_d04"] for g,r in valid] if fixed else []
    wins = Counter(r["unique"] for _,r in scored if r["unique"])
    return dict(n=len(groups), paired=len(valid), fixed=fixed, qualified=" ".join(safe),
                fixed_mean=mean(g[fixed]["return_d04"] for g,_ in valid) if fixed else None,
                best_mean=mean(r["best"] for _,r in valid) if fixed else None,
                gain=mean(gains) if gains else None, normalized=sum(gains)/len(groups) if gains else None,
                effective=sum(r["effective"] for _,r in scored),
                diverse=sum(n>=G["exclusive"] for n in wins.values()),
                rescues=sum(not g["C3"]["win"] and r["best"] is not None for g,r in scored))


def describe(scope, groups, arm, family):
    rows = [g[arm] for g in groups]
    paired = [g for g in groups if g["C3"]["win"] and g[arm]["win"]]
    values = [r["return_d04"] for r in rows]
    worst = min(rows,key=lambda r:(r["win"],r["return_d04"]))
    wins = sum(r["win"] for r in rows)
    ranks = [classify(g, FAMILIES[family]) for g in groups] if family else []
    def metric(key, cap=None):
        return mean(r[key] if r["win"] or cap is None else r[cap] for r in rows)
    def pair(key, a=arm):
        return mean(g[a][key] for g in paired) if paired else None
    def p95(a):
        return np.percentile([g[a]["elapsed_s"] for g in paired],95) if paired else None
    delta = [(g[arm]["return_d04"]-g["C3"]["return_d04"]) for g in paired]
    pct = 100*(pair("energy_kJ")/pair("energy_kJ","C3")-1) if paired else None
    dt = p95(arm)-p95("C3") if paired else None
    return dict(scope=scope, family=family, arm=arm, n=len(rows), win=wins, full=sum(r["full"] for r in rows),
                safe_return=sum(r["safe_return"] for r in rows), fail_rate=1-wins/len(rows),
                added=sum(g["C3"]["win"] and not g[arm]["win"] for g in groups),
                rescued=sum(not g["C3"]["win"] and g[arm]["win"] for g in groups),
                decisions=sum(r["decision"] is not None for r in rows),
                exclusive=sum(r["unique"]==arm for r in ranks) if ranks else None,
                clear=sum(r["unique"]==arm and (r["gap"] is None or r["gap"]>=G["range"]) for r in ranks) if ranks else None,
                mean_d04=mean(values), sd_d04=stdev(values), p05_d04=np.percentile(values,5),
                worst=worst["seed"], worst_d04=worst["return_d04"], energy_kJ=metric("energy_kJ"),
                elapsed_s=metric("elapsed_s"), p95_s=np.percentile([r["elapsed_s"] for r in rows],95),
                joint=len(paired), joint_d04=pair("return_d04"), joint_kJ=pair("energy_kJ"),
                joint_s=pair("elapsed_s"), delta_pct=pct, delta_p95_s=dt,
                energy_pass=int(pct is not None and pct<=CFG["deployment"]["energy_pct"]),
                time_pass=int(dt is not None and dt<=CFG["deployment"]["p95_delta_s"]),
                better=sum(x>G["tie"] for x in delta), worse=sum(x<-G["tie"] for x in delta),
                tied=sum(abs(x)<=G["tie"] for x in delta),
                capped_kJ=metric("energy_kJ","initial_kJ"),
                capped_s=mean(r["elapsed_s"] if r["win"] else 1500 for r in rows),
                rebrakes=sum(r["rebrakes"] for r in rows), same=sum(r["same_rebrakes"] for r in rows),
                failures=" ".join(str(r["seed"]) for r in rows if not r["win"]))


def export(rows):
    maps = {(s,str(i)):{} for s,seeds in OPEN.items() for i in seeds}
    for r in rows:
        group = maps[r["split"],str(r["seed"])]
        if r["arm"] in group:
            raise ValueError("duplicate arm")
        group[r["arm"]] = r
    if any(set(g)!=set(ARMS) for g in maps.values()):
        raise ValueError("incomplete batch, veto")
    all_groups = list(maps.values())
    splits = {s:[g for (k,_),g in maps.items() if k==s] for s in OPEN}
    new = splits["new"]
    save("pairs.csv", rows)
    save("summary.csv", [describe(s,groups,a,"") for s,groups in splits.items() for a in ARMS])
    actions, bounds, detail = [], [], []
    for name,arms in FAMILIES.items():
        for scope,groups in (("all",all_groups),("new",new)):
            actions.extend(describe(scope,groups,a,name) for a in arms)
        result = oracle(new,arms)
        bounds.append(dict(family=name, omitted="", **result))
        for i,g in enumerate(new):
            seed = g["C3"]["seed"]
            bounds.append(dict(family=name, omitted=seed, **oracle(new[:i]+new[i+1:],arms)))
            r = classify(g,arms)
            fixed = result["fixed"]
            value = g[fixed]["return_d04"] if fixed else None
            detail.append(dict(family=name,seed=seed,c3_win=g["C3"]["win"], **r, fixed=fixed,
                               fixed_d04=value, gain=r["best"]-value if fixed and g["C3"]["win"] else None))
    save("actions.csv",actions)
    save("oracle.csv",detail)
    save("jackknife.csv",bounds)
    gates = []
    def gate(key, actual, target, passed):
        gates.append(dict(gate=key,actual=actual,target=target,status="PASS" if passed else "FAIL"))
    for (s,groups),target in zip(list(splits.items())[:4],G["historical"],strict=True):
        count = sum(g["A0"]["win"] and g["C3"]["win"] and g["C3"]["historical_match"] for g in groups)
        gate("1_"+s, count,target,count==target)
    equal = sum(g["A0"]["equal_C3"] for g in all_groups)
    gate("1_frames",equal,138,equal==138)
    b = bounds[0]
    for key in ("effective","diverse","gain"):
        gate(("3_" if key=="gain" else "2_")+key,b[key],">="+str(G[key if key!="diverse" else "actions"]),
             b[key] is not None and b[key]>=G[key if key!="diverse" else "actions"])
    for key,val in dict(direct=sum(r["direct"] for r in rows),physical=sum(r["violations"] for r in rows),
                        public=sum(not r["snapshot_match"] for r in rows),
                        no_decision=sum(r["decision"] is None and not r["equal_C3"] for r in rows),
                        guard=sum(r["same_rebrakes"] for r in rows if r["guard"])).items():
        gate("4_"+key,val,0,val==0)
    save("gates.csv", gates)
    print(b, gates, flush=True)
