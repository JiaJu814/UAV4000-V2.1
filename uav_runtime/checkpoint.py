"""Local atomic snapshots at completed batch boundaries, including partial PPO rolls."""
import os

import numpy as np
import torch


def _plain(obj):
    # weights_only load needs no pickled classes or NumPy globals.
    if isinstance(obj, np.ndarray):
        return {"_ndarray": torch.from_numpy(obj)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_plain(v) for v in obj)
    return obj


def _unpack(obj):
    if isinstance(obj, dict):
        if set(obj) == {"_ndarray"}:
            return obj["_ndarray"].numpy()
        return {k: _unpack(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_unpack(v) for v in obj)
    return obj


def save(folder, identity, steps, flights, learner):
    agent = learner.agent
    state = dict(identity=identity, steps=steps, updates=agent.updates,
                 flights=flights.snapshot(), buffer=learner.buffer_state(),
                 parts={k: getattr(agent, k).state_dict() for k in learner.components},
                 rng=agent.rng.bit_generator.state, cpu=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state() if agent.device.type == "cuda" else None)
    tmp = folder / "resume.tmp"
    current = folder / "resume.pt"
    with tmp.open("wb") as stream:
        torch.save(_plain(state), stream)
        stream.flush()
        os.fsync(stream.fileno())
    if current.exists():
        os.replace(current, folder / "previous.pt")
    os.replace(tmp, current)


def restore(folder, identity, flights, learner):
    src = folder / "resume.pt"
    if not src.exists():
        src = folder / "previous.pt"
    state = _unpack(torch.load(src, map_location="cpu", weights_only=True))
    if state["identity"] != identity:
        raise ValueError("Checkpoint and job differ; preserve the original configuration")
    agent = learner.agent
    for name in learner.components:
        getattr(agent, name).load_state_dict(state["parts"][name])
    learner.load_buffer(state["buffer"])
    flights.restore(state["flights"])
    agent.updates = state["updates"]
    agent.rng.bit_generator.state = state["rng"]
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return state["steps"]
