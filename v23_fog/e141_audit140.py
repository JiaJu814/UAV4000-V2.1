"""Read E140 archives only. No policy inference or simulator steps."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import statistics as st
import sys

import torch
from uav_cont.config import get_spec
from v22_fog.replay_checkpoint import read_file
from .precheck137 import read


def main(root):
    out = Path("experiments/V2.3/E140_c1rl")
    remote = root/"e140_remote_out/outputs/V23/E140_t4"
    local = root/"e140_local_eval"
    for path, name in [(local/"pairs.csv", "dev_pairs.csv"), (local/"dev.jsonl.gz", "dev_trace.jsonl.gz"),
                       (local/"summary.csv", "dev_summary.csv"), (remote/"metrics.jsonl", "metrics_t4.jsonl"),
                       (remote.parents[2]/"tests.txt", "tests_cuda_t4.txt"),
                       (remote.parents[2]/"run.log", "run_cuda_t4.log"),
                       (root/"e140_local_eval.log", "eval_local_numpy226.log"),
                       (root/"e140_colab_usage.txt", "colab_usage.txt")]:
        assert path.read_bytes() == (out/name).read_bytes(), name
    events = [json.loads(line) for line in (out/"metrics_t4.jsonl").read_text().splitlines()]
    json.dumps(events, allow_nan=False)
    assert events[-1] == json.loads((remote/"status.json").read_text())
    key = events[0]["identity"]
    for name, event in (("final", events[-2]), ("resume", events[-3])):
        sha = hashlib.sha256((remote/(name+".pt")).read_bytes()).hexdigest()
        assert sha == event["sha256"]
        print(name, sha)
    assert (local/"final.pt").read_bytes() == (remote/"final.pt").read_bytes()
    a, b = read_file(local/"final.pt", key, "actor"), read_file(remote/"resume.pt", key)
    assert a["weights"].keys() == b["weights"].keys()
    assert all(torch.equal(w, b["weights"][k]) for k,w in a["weights"].items())
    print("identical tensors",len(a["weights"]), b["steps"], b["updates"], b["active"], b["delta"])
    updates = [r for r in events if r["event"] == "update"]
    for u in updates:
        ret = [e["return_d04"] for e in u["episodes"]]
        if ret:
            print(u["steps"],len(ret),st.mean(ret),st.stdev(ret),st.pstdev(ret))
    for values in ([u["value_mse"]*.5/u["loss"] for u in updates],
                   [.5*u["value_mse"]/(.5*u["value_mse"]+abs(u["policy_loss"])) for u in updates],
                   [u["grad_norm"]/.5 for u in updates]):
        print(min(values),max(values))
    refs = {(r["seed"],r["group"]):r for r in read(out.parent/"E139_ablation/pairs.csv") if r["split"]=="dev"}
    spec = get_spec("DJI M3E")
    def recover(r, coverage):
        assert r["win"] == "1"
        cost = float(r["energy_kJ"])*1000-spec.takeoff_energy_j-spec.landing_energy_j
        return (.1*(20*int(r["done"])-.001*cost-2*int(r["walls"])+150)
                +1.2*float(r["rx_s"])-.2*int(r["steps"])+.08*float(r[coverage])+.4*int(r["found"]))
    with gzip.open(out/"dev_trace.jsonl.gz","rt") as f:
        traces = {str(t["row"]["seed"]):t["trace"] for t in map(json.loads,f)}
    rows = []
    for r, ref in zip(read(out/"dev_pairs.csv"),read(out/"reference.csv"),strict=True):
        seed = r["seed"]
        trace = traces[seed]
        assert len(trace)==int(r["steps"]) and ref["seed"]==seed
        val = float(r["return_d04"])
        assert abs(sum(t[-1] for t in trace)-val)<1e-9
        row = dict(seed=seed,E140=val,abs_error=abs(val-recover(r,"coverage_pct")))
        for arm in ("C3","P3"):
            base = refs[seed,arm]
            assert r["map_hash"]==ref["map_hash"]==base["map_hash"]
            for unit,col in (("kJ","energy_kJ"),("s","elapsed_s")):
                assert abs(float(ref[arm+"_"+unit])-float(base[col]))<1e-9
            row[arm] = recover(base,"coverage")
            row["delta_"+arm] = val-row[arm]
        rows.append(row)
    assert len(rows)==len(traces)==50 and max(r["abs_error"] for r in rows)<1e-9
    for k in list(rows[0])[1:]:
        x = [r[k] for r in rows]
        print(k,st.mean(x),st.stdev(x),min(x),max(x),sum(t<0 for t in x))
    with (out/"returns.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
