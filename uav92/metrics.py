import numpy as np

def episode(info, reward):
    return {
        "success_rate": float(info["success"]),
        "total_energy_J": info["move_energy_J"] + info["collect_energy_J"] + info["takeoff_energy_J"] + info["landing_energy_J"],
        "move_energy_J": info["move_energy_J"],
        "collect_energy_J": info["collect_energy_J"],
        "collected_nodes": info["collected_nodes"],
        "total_steps": info["steps"],
        "battery_remaining_J": info["battery_remaining_J"],
        "battery_remaining_pct": info["battery_remaining_pct"],
        "reward": reward,
    }

def summarize(rows):
    if not rows:
        raise ValueError("empty rows")
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        out[k] = float(np.mean(vals))
        out[k + "_std"] = float(np.std(vals))
    return out
