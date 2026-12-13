import csv
import json
from pathlib import Path

TRAIN = ("step", "mean_reward", "success_rate", "mean_energy_J", "mean_collected")
EVAL = ("drone", "radius", "algorithm", "seed", "success_rate", "total_energy_J",
        "move_energy_J", "collect_energy_J", "collected_nodes", "total_steps",
        "battery_remaining_J", "battery_remaining_pct")


def new_run(path, config):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=False)
    (p / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def append_csv(path, fields, row):
    p = Path(path)
    new = not p.exists()
    missing = set(fields) - set(row.keys())
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
