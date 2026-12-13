import numpy as np

def finish(rows, cfg):
    obs, actions, rewards, values, logp, next_values, terminated, truncated = map(np.asarray, zip(*rows))
    T = len(rows)
    adv = np.zeros(T, dtype=np.float32)
    gae = np.float32(0)
    for t in reversed(range(T)):
        delta = rewards[t] + cfg.gamma * next_values[t] * (1 - terminated[t]) - values[t]
        gae = delta + cfg.gamma * cfg.gae_lambda * (1 - terminated[t]) * (1 - truncated[t]) * gae
        adv[t] = gae
    returns = adv + values
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return obs, actions, logp, adv, returns
