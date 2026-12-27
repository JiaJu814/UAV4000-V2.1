"""Read-only paired audit of local E65 weights, logs and full precision paths."""
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .axis_live import ARMS, BASE, make_job, cp
from .axis_head import AxisLearner as ARLearner
from .job import weight_hash

DOC=Path("experiments/V2.3/E65_axis_pilot")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def audit(arm):
    root=BASE/arm
    key=f"D04-{arm}-42"
    logs=root/"logs"/key
    folder=root/"checkpoints"/key
    job=make_job(arm)
    s,source=cp.restore(folder,job.identity())
    assert source=="resume.pt" and s["status"]=="finished" and s["steps"]==12000
    l=ARLearner(job)
    l.restore(s["learner"],12000)
    dev,=read(logs/"dev.json")
    assert weight_hash(l.actor)==dev["actor_sha256"] and l.updates==600
    assert len(dev["rows"])==50 and dev["steps"]==12000
    live=read(root/("live-1.json"))
    assert live["matched"] and not live["offline"]
    events=[json.loads(x) for x in (logs/"events.jsonl").read_text().splitlines()]
    # Both jobs ran uninterrupted. Do not count late checkpoint reads as live recovery.
    observed=any(x["steps"]==2016 and x["source"]=="resume.pt" for x in events)
    prev=cp.read_file(folder/"previous.pt",job.identity())
    assert prev["steps"]==10000 and prev["status"]=="running"
    flights,learner=job.components()
    flights.restore(prev["flights"])
    learner.restore(prev["learner"],10000)
    assert learner.updates==500
    print(arm,"previous restored",prev["steps"],"live plan",observed)
    alerts=[json.loads(x) for x in (logs/"alerts.jsonl").read_text().splitlines()]
    assert not any(x["pause"] for x in alerts)
    last=json.loads((folder/s["log"]).read_text().splitlines()[-1])
    proof=dict(recovery_required=arm=="independent",recovery_observed=observed,previous_loaded=10000,live=live,updates=l.updates,episodes=len(s["episodes"]),actor=dev["actor_sha256"],
               exposure=last["exposure"],alerts=Counter(x["kind"] for x in alerts),events=events)
    return dev["rows"],proof


def stats(r):
    path=np.array(r["path_m"])[1:]
    assert path.shape==(600,2) and np.isfinite(path).all()
    tail=path[-121:]
    span=np.linalg.norm(np.ptp(tail,axis=0))
    arc=np.linalg.norm(np.diff(tail,axis=0),axis=1).sum()
    return dict(win=int(r["success"]),full=int(r["full"]),nodes=r["collected_nodes"],
                service=100*r["service_fraction"],coverage=100*r["coverage"],
                kJ=r["total_energy_j"]/1000,edge=100*(np.minimum(path,4000-path).min(1)<=5).mean(),
                stall=int(span<=5),loop=int(span<=250 and arc>=max(300,3*span)))


def main():
    rows=[]
    proof={}
    for arm in ARMS:
        dev,proof[arm]=audit(arm)
        assert proof[arm]["exposure"]==read(DOC.parent/"E37_pilot"/"evidence.json")[arm]["exposure"]
        ref=read(BASE.parent/"E37"/arm/"logs"/f"D04-{arm}-42"/"dev.json")[0]["rows"]
        for seed,(a,b) in enumerate(zip(ref,dev,strict=True),23000):
            assert seed==a["map_seed"]==b["map_seed"] and a["map_hashes"]==b["map_hashes"]
            x,y=stats(a),stats(b)
            rows.append(dict(seed=seed,arm=arm,reason=b["reason"],**{"ref_"+k:v for k,v in x.items()},**y))
        rr=rows[-50:]
        print(arm,proof[arm]["alerts"],Counter(r["reason"] for r in rr))
        for k in y:
            diff=[r[k]-r["ref_"+k] for r in rr]
            print(k,*[round(float(np.mean([r[p+k] for r in rr])),4) for p in ("ref_","")],
                  sum(v>0 for v in diff),sum(v<0 for v in diff))
    with (DOC/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (DOC/"evidence.json").write_text(json.dumps(proof,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
