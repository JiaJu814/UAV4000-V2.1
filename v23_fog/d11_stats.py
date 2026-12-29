"""Map-level units, paired percentile intervals and fixed E142 gates."""
import csv
import numpy as np
from .d11 import C, N, OUT

METHODS = ("B", "R0", "R2", "R5")
QUANT = (.5, .9, .95)


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def describe(values):
    x = np.array([v for v in values if v is not None], float)
    if not np.isfinite(x).all():
        raise ValueError("not finite")
    if not len(x):
        return dict(n=0, mean=None, sd=None, median=None, p90=None, p95=None, lo=None, hi=None)
    m, a, b = np.quantile(x, QUANT)
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1) if len(x)>1 else None,
                median=m, p90=a, p95=b, lo=x.min(), hi=x.max())


def node_metrics(nodes):
    assert len(nodes) == N
    delays = [min(C["cap"], r["delay"]) if r["delay"] is not None else C["cap"] for r in nodes]
    out = dict(L=sum(delays)/N, capped=delays.count(C["cap"]))
    for key in ("delay", "enter_delay", "enter_J", "service_s", "error1", "error2",
                "error4", "error_last", "entropy2", "entropy_last", "hit_queries", "hit_steps"):
        stats = describe(r[key] for r in nodes)
        for s in ("n","mean","median","p90","hi"):
            out[key+"_"+s] = stats[s]
    return out


def paired(x, y):
    delta = np.asarray(x, float)-np.asarray(y, float)
    out = describe(delta)
    if len(delta):
        rng = np.random.default_rng(C["rng"])
        idx = rng.integers(len(delta), size=(C["bootstrap"], len(delta)))
        lower, upper = np.quantile(delta[idx].mean(axis=1), C["ci"])
    else:
        lower = upper = None
    return dict(**out, ci_low=lower, ci_high=upper, negative=int((delta<0).sum()),
                equal=int((delta==0).sum()), positive=int((delta>0).sum()))


# Per-map quantiles in pairs are separate from across-map quantiles.
METRICS = ("L capped win full safe_return done found d04 steps elapsed_s energy_kJ distance_m "
           "coverage_pct first_rx_s success_steps success_s success_kJ M entropy_M "
           "delay_mean enter_delay_mean enter_J_mean service_s_mean error1_median error2_median "
           "error4_median error_last_median entropy2_mean entropy_last_mean hit_queries_median "
           "hit_steps_median hit_steps_n rx_s service_pct queries waits walls").split()


def summarize(rows):
    groups = {a:sorted([r for r in rows if r["arm"]==a], key=lambda r:r["seed"]) for a in C["arms"]}
    seeds = list(range(C["first"], C["last"]+1))
    if any([r["seed"] for r in rs]!=seeds for rs in groups.values()):
        raise ValueError("incomplete maps")
    if any(len({r["map_hash"] for r in rs}) != 1 for rs in zip(*groups.values(), strict=True)):
        raise ValueError("map mismatch")
    summary, effects, counts = [], [], []
    for arm, group in groups.items():
        counts.append(dict(arm=arm, n=len(group), **{
            k:sum(r["failure"]==k for r in group)
            for k in ("success","not_found_all","incomplete_service","no_return","landing_energy","energy")}))
        for k in METRICS:
            summary.append(dict(arm=arm, metric=k, **describe(r[k] for r in group)))
            if arm != "B":
                valid = [(r[k], b[k]) for r,b in zip(group, groups["B"], strict=True)
                         if r[k] is not None and b[k] is not None]
                effects.append(dict(arm=arm, metric=k, **paired([v for v,_ in valid], [w for _,w in valid])))
    gates = []

    def gate(arm, key, actual, threshold, passed):
        gates.append(dict(arm=arm, gate=key, value=actual, criterion=threshold,
                          result="PASS" if passed else "FAIL"))
    gate("all","integrity",len(rows),"50 matched x 6, checks passed",True)
    for arm in METHODS[1:]:
        checks = []
        for k, threshold in (("M", C["min_gain_m"]), ("L", C["min_gain_steps"])):
            e = next(r for r in effects if r["arm"]==arm and r["metric"]==k)
            ok = e["n"]==len(seeds) and e["mean"]<=-threshold and e["ci_high"]<0
            gate(arm,k,f'{e["n"]} | {e["mean"]} | {e["ci_high"]}',
                 f'50 | mean <= -{threshold} | upper95 < 0',ok)
            checks.append(ok)
        loss = sum(b["win"] > r["win"] for b,r in zip(groups["B"],groups[arm],strict=True))
        wins = sum(r["win"] for r in groups[arm])
        ok = loss<=C["max_new_failure"] and wins>=C["min_win"]
        gate(arm,"safety",f"{loss} | {wins}","new failures = 0 | wins >= 1",ok)
        gate(arm,"D11" if arm=="R5" else "diagnostic",sum(checks)+int(ok),"3 of 3",all(checks) and ok)
    return {"summary.csv":summary,"effects.csv":effects,"failures.csv":counts,"gates.csv":gates}
