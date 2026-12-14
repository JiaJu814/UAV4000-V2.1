"""Pilot reporting only. Never used to select training actions."""
from collections import deque
from .config import STEP_M, N_TARGETS
from .maps import make_map
from .uav_env import UAVEnv

METRICS = ("collection_pct", "success_pct", "two_step_return_pct", "stuck_episode_pct",
           "wall_pct", "full_collection_pct", "mean_collected", "mean_steps", "mean_reward",
           "total_energy_J", "move_energy_J", "collect_energy_J", "battery_remaining_pct",
           "distance_m", "move_collect_s", "backtrack_pct", "revisit_pct", "repeated_edge_pct")


class TrainingCounts:
    def __init__(self, previous):
        self.completed = previous
        self.epoch_count = 0
        self.loss = None

    def step(self, state, info, reward, done):
        if done:
            self.completed += 1
            self.epoch_count += 1

    def update(self, state, loss):
        self.loss = loss


def draw_extremes(path, job, rows, actions):
    from .display import Tracks
    def rank(i):
        r = rows[i]
        return (r["success"], r["collected"], -r["cycles"]/max(1, r["steps"]-1),
                -r["energy_J"], -r["steps"], -r["map_seed"])
    order = sorted(range(len(rows)), key=rank)
    d, radius, algorithm, seed = job
    # Replay the exact batched actions only for the selected maps, without re-inference.
    for name, i in (("best", order[-1]), ("worst", order[0])):
        row = rows[i]
        env = UAVEnv("DJI " + d, radius)
        _, info = env.reset(targets=make_map(row["map_seed"]))
        track = Tracks(path, [row["map_seed"]], algorithm, seed)
        track.begin(0, env, info)
        track.name = f"{name} / map_{row['map_seed']}"
        for action in actions[i]:
            before = env.mask.copy()
            _, reward, term, trunc, info = env.step(action)
            track.add(env, info, action, reward, before)
        if not (term or trunc) or info["collected_nodes"] != row["collected"]:
            raise RuntimeError("Trajectory replay mismatch")
        track.draw(track.root / (name + ".png"), env, info, trunc)
        row["selected"] = name
        row["actions"] = actions[i]


def assess(agent, drone, radius, seeds, export=None):
    envs = [UAVEnv(drone, radius) for _ in seeds]
    obs = [e.reset(targets=make_map(seed))[0] for e, seed in zip(envs, seeds)]
    history = [deque([(e.pos, e.mask.tobytes())], maxlen=2) for e in envs]
    seen = [{e.pos} for e in envs]
    edges = [set() for _ in envs]
    actions = [[] for _ in envs]
    rows = [dict(map_seed=s, cycles=0, wall=0, longest_streak=0, reward=0.,
                 backtracks=0, revisits=0, repeated_edges=0) for s in seeds]
    streak = [0] * len(envs)
    active = list(range(len(envs)))
    while active:
        batch = [obs[i] for i in active]
        choices = (agent.act_batch(batch) if hasattr(agent, "act_batch")
                   else [agent.act(o, explore=False) for o in batch])
        remaining = []
        for i, choice in zip(active, choices):
            e, row = envs[i], rows[i]
            old = e.pos
            action = int(choice)
            if export:
                actions[i].append(action)
            obs[i], reward, term, trunc, info = e.step(action)
            row["reward"] += reward
            key = (e.pos, e.mask.tobytes())
            repeat = len(history[i]) == 2 and key == history[i][0]
            if old != e.pos:
                edge = tuple(sorted((old, e.pos)))
                row["repeated_edges"] += int(edge in edges[i])
                edges[i].add(edge)
                row["backtracks"] += int(len(history[i]) == 2 and e.pos == history[i][0][0])
                row["revisits"] += int(e.pos in seen[i])
                seen[i].add(e.pos)
            history[i].append(key)
            row["cycles"] += int(repeat)
            row["wall"] += int(info["hit_wall"])
            streak[i] = streak[i] + 1 if repeat else 0
            row["longest_streak"] = max(row["longest_streak"], streak[i])
            if term or trunc:
                count = info["collected_nodes"]
                row.update(steps=e.steps, collected=count, success=bool(info["success"]),
                           energy_J=e.spec.initial_full_energy_j-info["battery_remaining_J"],
                           move_J=info["move_energy_J"], collect_J=info["collect_energy_J"],
                           battery_pct=info["battery_remaining_pct"],
                           distance_m=(e.steps-row["wall"])*STEP_M,
                           move_collect_s=e.steps*STEP_M/e.spec.horizontal_cruise_speed_ms
                                          + count*e.spec.collection_time_s)
            else:
                remaining.append(i)
        active = remaining
    if export:
        draw_extremes(*export, rows, actions)
    def total(key):
        return sum(row[key] for row in rows)
    n, steps = len(rows), total("steps")
    moves = max(1, steps-total("wall"))
    return dict(collection_pct=100*total("collected")/(N_TARGETS*n),
                success_pct=100*total("success")/n,
                two_step_return_pct=100*total("cycles")/max(1, steps-n),
                stuck_episode_pct=100*sum(r["longest_streak"] >= 8 for r in rows)/n,
                wall_pct=100*total("wall")/steps,
                full_collection_pct=100*sum(r["collected"] == N_TARGETS for r in rows)/n,
                mean_collected=total("collected")/n, mean_steps=steps/n,
                mean_reward=total("reward")/n, total_energy_J=total("energy_J")/n,
                move_energy_J=total("move_J")/n, collect_energy_J=total("collect_J")/n,
                battery_remaining_pct=total("battery_pct")/n, distance_m=total("distance_m")/n,
                move_collect_s=total("move_collect_s")/n,
                backtrack_pct=100*total("backtracks")/max(1, steps-n),
                revisit_pct=100*total("revisits")/moves,
                repeated_edge_pct=100*total("repeated_edges")/moves, maps=rows)
