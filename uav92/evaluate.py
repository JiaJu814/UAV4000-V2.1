from .uav_env import UAVEnv
from .metrics import episode, summarize

def evaluate(policy, maps, drone='DJI M4E', radius=0, *, trace=None, report=None,
             batch_size=16):
    """Evaluate independent maps in batches, preserving map and report order."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if trace is not None or batch_size == 1 or not hasattr(policy, "act_batch"):
        return _evaluate_serial(policy, maps, drone, radius, trace=trace, report=report)
    maps = list(maps)
    rows = []
    for start in range(0, len(maps), batch_size):
        envs = [UAVEnv(drone, radius) for _ in maps[start:start + batch_size]]
        observations = [env.reset(targets=targets)[0]
                        for env, targets in zip(envs, maps[start:start + batch_size])]
        rewards = [0.0] * len(envs)
        finished = {}
        active = list(range(len(envs)))
        while active:
            actions = policy.act_batch([observations[i] for i in active])
            if len(actions) != len(active):
                raise ValueError("act_batch returned incorrect action count")
            remaining = []
            for i, action in zip(active, actions):
                observations[i], r, terminated, truncated, info = envs[i].step(int(action))
                rewards[i] += r
                if terminated or truncated:
                    finished[i] = info
                else:
                    remaining.append(i)
            active = remaining
        for i in range(len(envs)):
            rows.append(episode(finished[i], rewards[i]))
            if report:
                report(start + i, finished[i], rewards[i])
    return summarize(rows)


def _evaluate_serial(policy, maps, drone='DJI M4E', radius=0, *, trace=None, report=None):
    rows = []
    for index, targets in enumerate(maps):
        env = UAVEnv(drone, radius)
        obs, initial = env.reset(targets=targets)
        if trace:
            trace.begin(index, env, initial)
        reward_sum = 0.0
        while True:
            action = policy.act(obs, explore=False)
            if trace:
                previous = env.mask.copy()
            obs, r, terminated, truncated, info = env.step(action)
            if trace:
                trace.add(env, info, action, r, previous)
            reward_sum += r
            if terminated or truncated:
                break
        rows.append(episode(info, reward_sum))
        if trace:
            trace.finish(env, info, truncated)
        if report:
            report(index, info, reward_sum)
    return summarize(rows)
