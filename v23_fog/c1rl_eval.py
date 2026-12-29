"""E140 final-only development scoring. No evaluator output is an input to PPO."""
from collections import Counter
import csv
import gzip
import json
import math
from statistics import mean

import numpy as np
import torch

from v22_fog.maps import seed_range
from .c1rl import Control, DOC, inputs
from .precheck137 import VERSION, public_done
from .public import PublicEnv

MEANS = ("found", "done", "coverage_pct", "service_pct", "rx_s", "energy_kJ", "steps",
         "elapsed_s", "walls", "holds", "brake_steps", "slow_steps", "direct", "rl_steps",
         "mismatch_steps", "return_d04")
DIFFS = ("delta_C3_s", "delta_C3_kJ", "delta_P3_s", "delta_P3_kJ")
PAIR = ("seed", "map_hash", "win", "full", "reason", "failure", *MEANS, "radius_m",
        "terminal_mps", "public_step", "strict_step", *DIFFS)
FAIL = ("not_found_all", "incomplete_service", "landing_energy", "no_return")
SUMMARY = ("n", "win", "full", *MEANS, *FAIL, "worst_seed", "joint_wins", *DIFFS)


def table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    if sorted(r["seed"] for r in rows) != list(range(23000, 23050)):
        raise ValueError("incomplete dev50")
    wins = [r for r in rows if r["win"]]
    worst = min(rows, key=lambda r: (r["win"], r["done"], -r["steps"], -r["energy_kJ"], r["seed"]))
    return dict(n=len(rows), win=len(wins), full=sum(r["full"] for r in rows),
                worst_seed=worst["seed"], joint_wins=len(wins),
                **{k: mean(r[k] for r in rows) for k in MEANS},
                **{k: sum(r["failure"] == k for r in rows) for k in FAIL},
                **{k: mean(r[k] for r in wins) if wins else None for k in DIFFS})


class Flight:
    def __init__(self, seed, registry, path, ref):
        self.env = PublicEnv(split="dev", sigma=0)
        p = self.env._plant
        p.registry = registry
        p.audit = True
        self.frame = self.env.reset(seed=seed)
        if registry.manifest[seed].combined != ref["map_hash"]:
            raise ValueError(f"E139 dev identity changed: {seed}")
        self.ref = ref
        self.control = Control(path)
        self.modes = Counter()
        self.public = self.strict = None
        self.mismatch = self.total = 0
        self.trace = []

    def tick(self, z):
        u, mode = self.control.decide(self.frame, z)
        self.frame, reward, term, trunc = self.env.step(u)
        p = self.env._plant
        self.modes[mode] += 1
        self.total += reward
        same = public_done(self.frame.service, VERSION)
        full = p.discovered.all() and not p.left_s.any()
        if same and self.public is None:
            self.public = p.steps
        if full and self.strict is None:
            self.strict = p.steps
        self.mismatch += int(same and not full)
        self.trace.append([mode, *u.tolist(), *p.pos.tolist(), p.rx_s, reward])
        return term or trunc

    def result(self):
        p = self.env._plant
        r = p.stats.finish(p._info(p.visible()))
        m = self.modes
        energy = r["total_energy_j"]/1000
        diffs = {f"delta_{g}_{unit}": value-float(self.ref[f"{g}_{unit}"]) if r["success"] else None
                 for g in ("C3", "P3") for unit, value in (("s", r["elapsed_s"]), ("kJ", energy))}
        row = dict(seed=p.map_seed, map_hash=self.ref["map_hash"], win=int(r["success"]),
                   full=int(r["full"]), reason=p.reason, failure=r["failure"] or "",
                   found=r["found_nodes"], done=r["collected_nodes"], coverage_pct=100*r["coverage"],
                   service_pct=100*r["service_fraction"], rx_s=p.rx_s, energy_kJ=energy, steps=p.steps,
                   elapsed_s=r["elapsed_s"], walls=r["walls"], holds=m["corner"]+m["hold"],
                   brake_steps=m["brake"], slow_steps=m["slow"], direct=m["direct"],
                   rl_steps=m["rl"], mismatch_steps=self.mismatch, return_d04=self.total,
                   radius_m=float(np.linalg.norm(p.pos)), terminal_mps=float(np.linalg.norm(p.vel)),
                   public_step=self.public, strict_step=self.strict, **diffs)
        if (not p.done or m["direct"] or not all(math.isfinite(row[k]) for k in MEANS)
                or bool(row["full"]) != (self.strict is not None)):
            raise ValueError("invalid evaluation")
        return row


@torch.no_grad()
def evaluate(model, registry, path, out, log):
    model.eval()
    with (DOC/"reference.csv").open(encoding="utf8") as f:
        refs = {int(r["seed"]): r for r in csv.DictReader(f)}
    active = [Flight(i, registry, path, refs[i]) for i in seed_range("dev")]
    rows = []
    device = next(model.parameters()).device
    with gzip.open(out/"dev.jsonl.gz", "wt", encoding="utf8") as trace:
        for t in range(1, 601):
            x = inputs([f.frame for f in active], [f.control for f in active], device)
            means = model.act(x)[0].tolist()
            pending = []
            for f, z in zip(active, means, strict=True):
                if f.tick(z):
                    row = f.result()
                    rows.append(row)
                    trace.write(json.dumps(dict(row=row, trace=f.trace), allow_nan=False)+"\n")
                    log("dev_map", **row)
                else:
                    pending.append(f)
            active = pending
            if t % 100 == 0:
                log("dev_progress", tick=t, finished=len(rows))
            if not active:
                break
    summary = summarize(rows)
    table(out/"pairs.csv", PAIR, sorted(rows, key=lambda r: r["seed"]))
    table(out/"summary.csv", SUMMARY, [summary])
    return summary
