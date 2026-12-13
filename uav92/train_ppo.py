import math

def train_ppo(env, agent, cfg, seed, on_eval, state=None, progress=None):
    if state is None:
        state = {"obs": env.reset()[0], "step": 0, "updates": 0}
    while state["step"] < cfg.steps:
        rows = []
        obs = state["obs"]
        for _ in range(min(cfg.rollout_size, cfg.steps - state["step"])):
            a, v, logp = agent.sample(obs)
            ns, r, t, u, info = env.step(a)
            next_v = 0.0 if t else agent.value(ns)
            rows.append((obs, a, r, v, logp, next_v, t, u))
            state["step"] += 1
            if progress:
                progress.step(state, info, r, t or u)
            if t or u:
                obs = env.reset()[0]
            else:
                obs = ns
        state["obs"] = obs
        loss = agent.update(rows)
        state["updates"] += cfg.update_epochs * math.ceil(len(rows) / cfg.mini_batch_size)
        if progress:
            progress.update(state, loss)
        if state["step"] % cfg.eval_every == 0:
            on_eval(state)
    return state
