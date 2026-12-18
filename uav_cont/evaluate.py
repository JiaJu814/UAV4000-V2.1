"""Deterministic evaluation for Step 1 continuous 2D UAV policies."""
import numpy as np
from .uav_env import UAVContEnv
from .maps import make_map


def evaluate_policy(drone: str, radius: float, policy_fn, map_seeds, map_mode: str = "continuous"):
    """Evaluate a deterministic policy_fn(env, obs) -> action_xy across map_seeds."""
    env = UAVContEnv(drone=drone, radius=radius, seed=0, map_mode=map_mode)
    records = []
    for mseed in map_seeds:
        targets = make_map(int(mseed), mode=map_mode)
        obs, _ = env.reset(seed=int(mseed), targets=targets)
        total_reward = 0.0
        wall_steps = 0
        while not env.done:
            action = policy_fn(env, obs)
            obs, r, _, _, info = env.step(action)
            total_reward += r
            if info["hit_wall"]:
                wall_steps += 1
        records.append({
            "map_seed": int(mseed),
            "success": bool(info["success"]),
            "collected": int(info["collected_nodes"]),
            "steps": int(info["steps"]),
            "distance_m": float(info["distance_m"]),
            "energy_J": float(info["total_energy_J"]),
            "battery_remaining_pct": float(info["battery_remaining_pct"]),
            "wall_steps": int(wall_steps),
            "required_s": env.required_s.tolist(),
            "remaining_s": env.left_s.tolist(),
            "elapsed_s": info["elapsed_s"],
            "rx_s": info["rx_s"],
            "hover_s": info["hover_s"],
            "service_fraction": info["service_fraction"],
            "rx_energy_J": info["collect_energy_J"],
            "reward": float(total_reward),
        })

    n = len(records)
    total_collected = sum(r["collected"] for r in records)
    total_energy_mj = sum(r["energy_J"] for r in records) / 1e6
    success_count = sum(1 for r in records if r["success"])
    return {
        "n_maps": n,
        "success_pct": 100.0 * success_count / max(1, n),
        "collection_pct": 100.0 * total_collected / max(1, 20 * n),
        "nodes_per_mj": (success_count * 20.0) / max(1e-9, total_energy_mj),
        "mean_reward": float(np.mean([r["reward"] for r in records])) if records else 0.0,
        "mean_distance_km": float(np.mean([r["distance_m"] for r in records])) / 1000.0 if records else 0.0,
        "mean_battery_pct": float(np.mean([r["battery_remaining_pct"] for r in records])) if records else 0.0,
        "maps": records,
    }
