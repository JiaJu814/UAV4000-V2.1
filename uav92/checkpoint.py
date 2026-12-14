import os
import tempfile
import time
import numpy as np
import torch

def _np2list(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [_np2list(v) for v in x]
    if isinstance(x, dict):
        return {k: _np2list(v) for k, v in x.items()}
    return x

def save(path, env, agent, state, meta):
    d = {}
    d["env"] = {k: _np2list(getattr(env, k)) for k in ("pos","mask","targets","steps","remaining","landing","done")}
    d["env"]["rng"] = env.rng.bit_generator.state
    d["state"] = {"obs": _np2list(state["obs"]), "step": state["step"], "updates": state["updates"]}
    if "replay" in state and state["replay"] is not None:
        r = state["replay"]
        d["state"]["replay"] = r.snapshot() if isinstance(r, GPUReplay) else {
            "buf": [_np2list(t) if t is not None else None for t in r.buf],
            "size": r.size, "pos": r.pos, "capacity": r.capacity,
            "rng": r.rng.bit_generator.state,
        }
    if hasattr(agent, "online"):
        d["agent"] = {"online": agent.online.state_dict(), "target": agent.target.state_dict(),
                      "opt": agent.opt.state_dict(), "rng": agent.rng.bit_generator.state,
                      "exploration": {k: getattr(agent, k) for k in
                                      ("left", "random_mode", "direction", "stats", "persistence")}}
    else:
        d["agent"] = {"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict(),
                      "opt": agent.opt.state_dict()}
    d["meta"] = dict(meta)
    d["meta"]["version"] = 2
    d["torch_cpu_rng"] = torch.random.get_rng_state()
    if torch.device(agent.device).type == "cuda":
        d["torch_cuda_rng"] = torch.cuda.get_rng_state_all()
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".")
    os.close(fd)
    torch.save(d, tmp)
    # Windows readers can briefly hold the destination open.
    for attempt in range(26):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 25:
                raise
            time.sleep(0.2)


from .agents.replay import Replay, GPUReplay


def _list2np(lst, dtype):
    return np.array(lst, dtype=dtype)


def load(path, env, agent, meta):
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d["meta"].get("version") != 2:
        raise ValueError("Incompatible checkpoint: start a new 66D run")
    if d["meta"] != dict(meta, version=2):
        raise ValueError("meta mismatch")

    env.pos = tuple(d["env"]["pos"])
    env.mask = _list2np(d["env"]["mask"], np.int8)
    env.targets = _list2np(d["env"]["targets"], np.int64)
    env.steps = int(d["env"]["steps"])
    env.remaining = float(d["env"]["remaining"])
    env.landing = float(d["env"]["landing"])
    env.done = bool(d["env"]["done"])
    env.rng.bit_generator.state = d["env"]["rng"]

    state = d["state"]
    obs = _list2np(state["obs"], np.float32)
    step = state["step"]
    updates = state["updates"]

    replay = None
    if "replay" in state and state["replay"] is not None:
        r = state["replay"]
        if "packed" in r:
            replay = GPUReplay.restore(r, agent.device)
        else:
            replay = Replay(r["capacity"], 0)
            replay.buf = [
                (np.asarray(t[0], np.float32), t[1], t[2], np.asarray(t[3], np.float32), t[4], t[5])
                if t is not None else None for t in r["buf"]
            ]
            replay.size = r["size"]
            replay.pos = r["pos"]
            replay.capacity = r["capacity"]
            replay.rng.bit_generator.state = r["rng"]

    if hasattr(agent, "online"):
        exploration = d["agent"]["exploration"]
        if agent.persistence != exploration["persistence"]:
            raise ValueError("Exploration block length mismatch")
        for key in ("left", "random_mode", "direction", "stats"):
            setattr(agent, key, exploration[key])
        agent.online.load_state_dict(d["agent"]["online"])
        agent.target.load_state_dict(d["agent"]["target"])
        agent.opt.load_state_dict(d["agent"]["opt"])
        agent.rng.bit_generator.state = d["agent"]["rng"]
    else:
        agent.actor.load_state_dict(d["agent"]["actor"])
        agent.critic.load_state_dict(d["agent"]["critic"])
        agent.opt.load_state_dict(d["agent"]["opt"])

    torch.random.set_rng_state(d["torch_cpu_rng"])
    if "torch_cuda_rng" in d and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(d["torch_cuda_rng"])

    return {"obs": obs, "step": step, "updates": updates, "replay": replay}
