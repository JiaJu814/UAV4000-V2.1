"""R6-A. The controller only receives position, velocity and VisibleNodes."""
import argparse
import json
import math

import numpy as np

from .config import FogConfig, WORLD
from .fog_env import FogEnv
from .maps import MapRegistry, seed_range
from .metrics import summarize


def waypoints(radius):
    left, right, ys = {600: (200, 3800, (500, 1500, 2500, 3500)),
                       800: (300, 3700, (650, 2000, 3350))}[radius]
    return np.array([(x, y) for i, y in enumerate(ys)
                     for x in ((right, left) if i % 2 else (left, right))], float)


def command(delta, cruise=False):
    d = np.linalg.norm(delta)
    if not d:
        return np.zeros(2)
    speed = 18. if cruise else min(20., d / WORLD.dt_s, math.sqrt(25. + 4.*d) - 5.)
    return delta * (speed / (WORLD.vmax * d))


def dwell_candidate(pos, vel, nodes, radius):
    vv = float(vel @ vel)
    candidates = []
    for node, xy, left in zip(nodes.ids, nodes.xy, nodes.left_s):
        delta = pos - xy
        outward = float(delta @ vel)
        d = np.linalg.norm(delta)
        if not (outward > 0. and radius - 60. < d <= radius):
            continue
        window = (math.sqrt(outward**2 + vv * (radius**2 - d**2)) - outward) / vv
        if window - WORLD.window_s < left:
            candidates.append((window, int(node)))
    return min(candidates)[1] if candidates else None


def sweep_order(pos, nodes):
    """Nearest-neighbour initialization, then 2-opt from fixed pos to fixed base."""
    points = dict(zip(map(int, nodes.ids), nodes.xy))
    remaining = set(points)
    points[-2] = np.asarray(pos, float)
    points[-1] = np.zeros(2)
    route = [-2]
    current = points[-2]
    while remaining:
        i = min(remaining, key=lambda j: (np.linalg.norm(points[j] - current), j))
        route.append(i)
        remaining.remove(i)
        current = points[i]
    route.append(-1)

    def edge(i, j):
        return np.linalg.norm(points[route[i]] - points[route[j]])

    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 2):
            for j in range(i + 1, len(route) - 1):
                if edge(i-1, j) + edge(i, j+1) < edge(i-1, i) + edge(j, j+1) - 1e-8:
                    route[i:j+1] = reversed(route[i:j+1])
                    improved = True
    return route[1:-1]


class ScanPolicy:
    def __init__(self, radius):
        self.radius = radius
        self.path = waypoints(radius)
        self.index, self.direction = 0, 1
        self.dwell = None
        self.route = []
        self.state = "SCAN"

    def act(self, pos, vel, nodes):
        if nodes.phase == "return":
            self.state = "RETURN_BASE"
            return command(-pos)
        active = dict(zip(map(int, nodes.ids), nodes.xy))
        if nodes.found == WORLD.n:
            self.state = "SWEEP_REMAINING"
            if not self.route:
                self.route = sweep_order(pos, nodes)
            self.route = [i for i in self.route if i in active]
            return command(active[self.route[0]] - pos)
        if self.dwell not in active:
            self.dwell = dwell_candidate(pos, vel, nodes, self.radius)
        if self.dwell is not None:
            self.state = "DWELL_FINISH"
            return command(active[self.dwell] - pos)
        self.state = "SCAN"
        if np.linalg.norm(self.path[self.index] - pos) <= 25.:
            if not 0 <= self.index + self.direction < len(self.path):
                self.direction *= -1
            self.index += self.direction
        return command(self.path[self.index] - pos, cruise=True)


def baseline(cfg, split="dev", registry=None):
    if split not in ("dev", "diagnostic"):
        raise PermissionError("P0 only accepts open evaluation maps")
    env = FogEnv(cfg, split=split, registry=registry, audit=True, geometry_audit=True)
    rows = []
    for seed in seed_range(split):
        policy = ScanPolicy(cfg.radius_m)
        env.reset(seed=seed)
        states = {}
        while not env.done:
            action = policy.act(env.pos.copy(), env.vel.copy(), env.visible())
            states[policy.state] = states.get(policy.state, 0) + 1
            _, _, _, _, info = env.step(action)
        rows.append(dict(env.stats.finish(info), state_steps=states,
                         map_hashes=env.registry.manifest[seed]._asdict()))
    return dict(drone=cfg.drone, radius_m=cfg.radius_m, horizon=cfg.horizon,
                split=split, metrics=summarize(rows), rows=rows)


def p0(limits=(600, 800), split="dev"):
    registry = MapRegistry()
    for drone in ("DJI M3E", "DJI M4E"):
        for radius in (600, 800):
            for horizon in limits:
                yield baseline(FogConfig("zero", radius, drone, horizon=horizon), split, registry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", choices=("dev", "diagnostic"), default="dev")
    parser.add_argument("--horizons", default="600,800")
    args = parser.parse_args(argv)
    for result in p0(tuple(map(int, args.horizons.split(","))), args.maps):
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
