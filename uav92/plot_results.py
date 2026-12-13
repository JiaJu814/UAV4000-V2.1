import argparse
import json
import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(runs, output):
    if not runs:
        raise ValueError("provide run directories")
    for r in runs:
        for file in ("config.json", "train_log.csv"):
            if not (Path(r) / file).is_file():
                raise FileNotFoundError(Path(r) / file)
    os.makedirs(output, exist_ok=False)
    for name in ("mean_energy_J", "success_rate", "mean_collected"):
        fig, ax = plt.subplots()
        for r in runs:
            cfg = json.loads((Path(r) / "config.json").read_text(encoding="utf8"))
            label = f"{cfg['drone']} r{cfg['radius']} {cfg['algorithm']} s{cfg['seed']}"
            with open(os.path.join(r, "train_log.csv")) as f:
                rows = list(csv.DictReader(f))
            if not rows:
                raise ValueError(f"Empty log in {r}")
            steps = [int(x["step"]) for x in rows]
            vals = [float(x[name]) for x in rows]
            ax.plot(steps, vals, label=label)
        ax.set_xlabel("Step"); ax.set_ylabel(name)
        ax.legend(); fig.tight_layout()
        p = os.path.join(output, f"{name}.png")
        if os.path.exists(p): raise FileExistsError(p)
        fig.savefig(p); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    plot(a.runs, a.output)
