"""Batched deterministic actions with scalar checks for near ties."""
import numpy as np
import torch


@torch.no_grad()
def greedy_batch(network, observations, device, scalar_action):
    if not len(observations):
        return np.empty(0, dtype=np.int64)
    obs = np.asarray(observations, dtype=np.float32)
    scores = network(torch.as_tensor(obs, device=device)).cpu().numpy()
    actions = scores.argmax(axis=1)
    top = np.partition(scores, -2, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    tolerance = 1e-5 * (1.0 + np.abs(scores).max(axis=1))
    for i in np.flatnonzero((margin <= tolerance) | ~np.isfinite(scores).all(axis=1)):
        actions[i] = scalar_action(observations[i], explore=False)
    return actions

