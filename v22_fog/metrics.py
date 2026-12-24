"""Episode audit only. No data path back to actions, discovery, reward or learning."""
from collections import Counter
from statistics import mean, stdev

import numpy as np

from uav_cont.geometry import serve
from .config import WORLD, REWARDS
from .coverage import update_coverage
from .polling import in_lens


class EpisodeAudit:
    def __init__(self, geometry=False):
        self.shadow = np.zeros(WORLD.n)
        self.shadow_rx = self.overlap = 0.
        self.query_cells = self.answers = 0
        self.first_find20_s = None
        self.approach_m = self.approach_s = 0.
        self.walls = 0
        self.r_eval = self.r_train = 0.
        self.alternatives = {}
        if geometry:
            for key in ("B_start", "C_end"):
                self.alternatives[key] = dict(nodes=np.zeros(WORLD.n, bool),
                                              grid=np.zeros((400, 400), bool), extra_hits=0)

    def receive(self, times, path, xy, radius):
        if self.shadow.any():
            self.shadow_rx += serve(times, path, xy, radius, self.shadow)

    def pause(self, times, path, xy, radius, left):
        # Real eligible nodes stay unfinished throughout the pause. Infinite backlog
        # measures the union of eligible intervals, without counting simultaneous links twice.
        if left.any():
            eligible = np.where(left > 0, WORLD.dt_s, 0.)
            self.overlap += serve(times, path, xy, radius, eligible)
        self.receive(times, path, xy, radius)

    def answer(self, window, xy, radius, fresh, left, area, at, all_found):
        self.answers += 1
        self.query_cells += area
        self.shadow[fresh] = left[fresh]
        if all_found and self.first_find20_s is None:
            self.first_find20_s = at
        if self.alternatives:
            a = in_lens(xy, window.q_start, window.q_end, radius)
            for name, alt in self.alternatives.items():
                q = window.q_start if name == "B_start" else window.q_end
                hit = in_lens(xy, q, q, radius)
                alt["nodes"] |= hit
                alt["extra_hits"] += int((hit & ~a).sum())
                update_coverage(alt["grid"], q, q, radius)

    def record(self, phase, distance, terms, wall):
        if phase == "collect" and distance > 100.:
            self.approach_s += WORLD.dt_s
            self.approach_m += terms["shaping"] * REWARDS.unit_m / REWARDS.shaping
        self.walls += int(wall)
        self.r_train += terms["r_train"]
        self.r_eval += terms["r_eval"]

    def finish(self, info):
        found, count = info["found_nodes"], info["collected_nodes"]
        if info["success"]:
            failure = None
        elif found < WORLD.n:
            failure = "not_found_all"
        elif count < WORLD.n:
            failure = "incomplete_service"
        elif info["reason"] == "landing_energy":
            failure = "landing_energy"
        else:
            failure = "no_return"
        fields = ("map_seed", "steps", "elapsed_s", "success", "reason", "collected_nodes",
                  "found_nodes", "rx_s", "hover_s", "distance_m", "total_energy_j", "energy_rem_j",
                  "query_energy_j", "rx_energy_j", "flight_energy_j", "covered_cells")
        row = {key: info[key] for key in fields}
        area = info["covered_cells"]
        row.update(failure=failure, full=count == WORLD.n, discovery=found / WORLD.n,
                   coverage=area / WORLD.fine**2, first_find20_s=self.first_find20_s,
                   service_fraction=info["audit_only"]["service_fraction"],
                   query_completed=self.answers, query_busy_s=info["query_s"],
                   query_started=self.answers + int(info.get("query_pending", False)),
                   query_overlap_eligible_s=self.overlap,
                   rx_loss_same_path_s=self.shadow_rx - info["rx_s"],
                   repeat_coverage=1. - area / self.query_cells if self.query_cells else None,
                   approach_m=self.approach_m, approach_s=self.approach_s, walls=self.walls,
                   r_eval=self.r_eval, r_train=self.r_train)
        if self.alternatives:
            geometry = {"A_intersection": dict(found=found, cells=area)}
            for name, alt in self.alternatives.items():
                n, total = int(alt["nodes"].sum()), int(alt["grid"].sum())
                geometry[name] = dict(found=n, cells=total, extra_nodes=n-found,
                                      extra_cells=total-area, extra_hits=alt["extra_hits"])
            row["geometry"] = geometry
        return row


def summarize(rows):
    """One condition/seed, including failures. Efficiency and approach are ratios of sums."""
    if not rows:
        raise ValueError("no episodes")
    n = len(rows)

    def total(key):
        return sum(r[key] for r in rows)

    wins = int(total("success"))
    full = int(total("full"))
    seconds = total("approach_s")
    energy = total("total_energy_j")
    result = dict(n=n, wins=wins, full_count=full, win=wins/n, full=full/n,
                  collection=total("collected_nodes")/(WORLD.n*n),
                  service=total("service_fraction")/n,
                  delivered_per_mj=WORLD.n*wins*1e6/energy if energy else None,
                  approach_mps=total("approach_m")/seconds if seconds else None,
                  failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
                  reasons=dict(Counter(r["reason"] for r in rows)))
    for key in ("discovery", "coverage", "query_busy_s", "query_overlap_eligible_s",
                "rx_loss_same_path_s", "r_eval", "steps", "total_energy_j"):
        if key in rows[0]:
            result[key] = total(key) / n
    return result


def paired_maps(reference, candidate):
    """Pair by seed and all three hashes. Deltas are candidate minus reference."""
    def keyed(rows):
        result = {r["map_seed"]: r for r in rows}
        if not result or len(result) != len(rows):
            raise ValueError("one episode per evaluation map required")
        return result

    left, right = keyed(reference), keyed(candidate)
    if left.keys() != right.keys():
        raise ValueError("different map sets")
    counts = dict(both=0, neither=0, gain=0, loss=0)
    pairs = []
    for seed in sorted(left):
        a, b = left[seed], right[seed]
        if a["map_hashes"] != b["map_hashes"]:
            raise ValueError(f"map identity mismatch at {seed}")
        outcome = (("both" if b["success"] else "loss") if a["success"]
                   else ("gain" if b["success"] else "neither"))
        counts[outcome] += 1
        pair = dict(map_seed=seed, outcome=outcome,
                    delta_nodes=b["collected_nodes"] - a["collected_nodes"])
        if outcome == "both":
            pair.update(delta_energy_j=b["total_energy_j"] - a["total_energy_j"],
                        delta_elapsed_s=b["elapsed_s"] - a["elapsed_s"])
        pairs.append(pair)
    return dict(counts=counts, rows=pairs, delta_pp=100*(counts["gain"]-counts["loss"])/len(pairs))


def seed_summary(by_seed):
    """One condition and one checkpoint, keeping original per-seed denominators."""
    if set(by_seed) != {42, 43, 44}:
        raise ValueError("incomplete three-seed comparison")
    for seed in (43, 44):
        paired_maps(by_seed[42], by_seed[seed])
    metrics = {s: summarize(rows) for s, rows in by_seed.items()}
    rates = {s: m["win"] for s, m in metrics.items()}
    return dict(per_seed=metrics, mean_win=mean(rates.values()), sd_win=stdev(rates.values()),
                worst_seeds=sorted(s for s, v in rates.items() if v == min(rates.values())))
