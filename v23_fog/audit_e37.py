"""Read-only paired audit of local E37 weights, logs and full precision paths."""
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .ar_live import ARMS, BASE, make_job, cp
from .ar_job import ARLearner
from .job import weight_hash

DOC=Path("experiments/V2.3/E37_pilot")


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
    live=read(root/("live-2.json" if arm=="independent" else "live-1.json"))
    assert live["matched"] and not live["offline"]
    events=[json.loads(x) for x in (logs/"events.jsonl").read_text().splitlines()]
    if arm=="independent":
        assert any(x["steps"]==2016 and x["source"]=="resume.pt" for x in events)
    alerts=[json.loads(x) for x in (logs/"alerts.jsonl").read_text().splitlines()]
    assert not any(x["pause"] for x in alerts)
    last=json.loads((folder/s["log"]).read_text().splitlines()[-1])
    proof=dict(live=live,updates=l.updates,episodes=len(s["episodes"]),actor=dev["actor_sha256"],
               exposure=last["exposure"],alerts=Counter(x["kind"] for x in alerts),events=events)
    return dev["rows"],proof


def main():
    rows=[]
    proof={}
    maps={}
    for arm in ARMS:
        dev,proof[arm]=audit(arm)
        for seed,r in enumerate(dev,23000):
            assert seed==r["map_seed"] and maps.setdefault(seed,r["map_hashes"])==r["map_hashes"]
            path=np.array(r["path_m"])[1:]
            assert path.shape==(600,2) and np.isfinite(path).all()
            edge=np.minimum(path,4000-path).min(axis=1)
            rows.append(dict(seed=seed,arm=arm,win=int(r["success"]),full=int(r["full"]),
                             nodes=r["collected_nodes"],coverage=100*r["coverage"],
                             kJ=r["total_energy_j"]/1000,edge=100*(edge<=5).mean(),
                             end_y=path[-1,1],reason=r["reason"]))
        subset=rows[-50:]
        print(arm,proof[arm]["alerts"],len(proof[arm]["exposure"]),Counter(r["reason"] for r in subset),
              sum(r["end_y"]==4000 for r in subset),
              {k:round(np.mean([r[k] for r in subset]),4) for k in ("win","full","nodes","coverage","kJ","edge")})
    print("same exposure",proof["independent"]["exposure"]==proof["persistent"]["exposure"])
    print(Counter(np.sign(b["nodes"]-a["nodes"]) for a,b in zip(rows[:50],rows[50:])))
    with (DOC/"pairs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (DOC/"evidence.json").write_text(json.dumps(proof,indent=2))


if __name__=="__main__":
    main()

