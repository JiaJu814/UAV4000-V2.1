"""Frozen CPU evaluation. No training interface accepts a sealed-map flag."""
import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from uav_cont.maps import make_map

from .batch import stack_frames
from .config import FogConfig, WORLD, MAPS
from .fog_env import FogEnv
from .maps import MapRegistry, require_open, seed_range, map_hashes
from .metrics import summarize
from .networks import Actor, weight_hash
from .replay_checkpoint import isolated_rng, read_file


@torch.no_grad()
def _evaluate(actor, envs, frames, hashes, intervention, *, trace=False):
    # Retain each terminated lane's final frame as a fixed shuffle donor.
    # Cyclic shift has no fixed points, even when only one episode remains active.
    rows = [None] * len(envs)
    delta = np.zeros(len(envs))
    variance = np.zeros(2)
    active_frames = 0
    paths = [[e.pos.tolist()] for e in envs] if trace else None
    audit = trace and envs[0].obs_dim == 99
    decisions = [[] for _ in envs] if audit else None
    while any(row is None for row in rows):
        vec, cov = stack_frames(frames)
        action = actor(vec, cov, intervention)
        if intervention == "normal":
            active = [i for i, r in enumerate(rows) if r is None]
            n_act = len(active)
            variance += np.asarray(
                actor.encoder.activation_variance(vec[active], cov[active])) * n_act
            active_frames += n_act
        else:
            change = torch.linalg.vector_norm(action - actor(vec, cov), dim=-1).numpy()
        for i, env in enumerate(envs):
            if rows[i] is not None:
                continue
            if intervention != "normal":
                delta[i] += change[i]
            frames[i], _, term, trunc, info = env.step(action[i].numpy())
            if audit:
                decisions[i].append([*action[i].tolist(),int(info["hit_wall"]),
                                     info["phase_start"],info["new_cells"],info["new_found"],
                                     info["dt_rx_s"],int(info["query_completed"]),
                                     *vec[i,85:].tolist()])
            if trace:
                paths[i].append(env.pos.tolist())
            if term or trunc:
                rows[i] = dict(env.stats.finish(info), map_hashes=hashes[env.map_seed]._asdict(),
                               action_delta=float(delta[i] / env.steps))
                if audit:
                    rows[i]["decisions"] = decisions[i]
                if trace:
                    rows[i].update(path_m=paths[i], radius_m=env.config.radius_m,
                                   horizon=env.config.horizon)
    result = dict(metrics=summarize(rows), rows=rows, intervention=intervention,
                  actor_sha256=weight_hash(actor))
    if intervention == "normal":
        result["conv1_variance"] = (variance / max(active_frames, 1)).tolist()
    else:
        result["mean_action_delta"] = float(np.mean([r["action_delta"] for r in rows]))
    return result


def validate(actor, dev_ids=range(23000, 23050), *, registry=None, intervention="normal",
             trace=False):
    seeds = [require_open(seed, "dev") for seed in dev_ids]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("expected distinct development maps")
    with isolated_rng():
        model = copy.deepcopy(actor).cpu().eval().requires_grad_(False)
        registry = registry or MapRegistry()
        envs = [FogEnv(model.encoder.cfg, split="dev", registry=registry, audit=True)
                for _ in seeds]
        frames = [e.reset(seed=m)[0] for e, m in zip(envs, seeds)]
        return _evaluate(model, envs, frames, registry.manifest, intervention, trace=trace)


def _verified(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise PermissionError("frozen file digest mismatch")
    return data


def independent_test(config, weights, manifest, *, config_sha256, weights_sha256, manifest_sha256):
    """Entry 06 only. Supply externally frozen digests and JSON {identity, seeds}.

    identity is the complete training job identity, seeds the ordered 100 test IDs.
    No files, maps or actor are returned to the training loop.
    """
    raw_cfg = _verified(config, config_sha256)
    raw_weights = _verified(weights, weights_sha256)
    frozen = json.loads(_verified(manifest, manifest_sha256))
    cfg = FogConfig.from_json(raw_cfg)
    identity = frozen["identity"]
    if (identity["config"] != cfg.to_json() or identity["config_sha256"] != config_sha256
            or identity["smoke"] or identity.get("quick")
            or frozen["seeds"] != list(seed_range("test"))
            or any(type(s) is not int for s in frozen["seeds"])):
        raise PermissionError("invalid test manifest")
    packet = read_file(io.BytesIO(raw_weights), identity, "actor")
    if packet["steps"] not in cfg.network.checkpoints:
        raise PermissionError("unregistered evaluation point")
    with isolated_rng():
        model = Actor(cfg, identity["algo"]).eval().requires_grad_(False)
        model.load_state_dict(packet["actor"])
        if packet["actor_sha256"] != weight_hash(model):
            raise PermissionError("wrong frozen actor")
        seen = [set(column) for column in zip(*packet["map_hashes"].values())]
        if len(seen) != 3:
            raise ValueError("missing training/development map hashes")
        envs, frames, hashes = [], [], {}

        class FrozenFlight(FogEnv):
            """Local to this verified invocation, never exposed to the runner."""
            def __init__(self):
                super().__init__(cfg, audit=True)
                self.split = "test"

            def _load_map(self, seed):
                if seed not in frozen["seeds"] or seed in hashes:
                    raise PermissionError("unlisted or repeated independent map")
                xy = make_map(seed)
                demands = np.random.default_rng([seed, MAPS.demand_stream]).uniform(
                    *WORLD.service_s, WORLD.n)
                hashes[seed] = map_hashes(xy, demands)
                for column, value in zip(seen, hashes[seed]):
                    if value in column:
                        raise ValueError("test map collision")
                    column.add(value)
                return xy, demands

        for seed in frozen["seeds"]:
            env = FrozenFlight()
            frames.append(env.reset(seed=seed)[0])
            envs.append(env)
        return _evaluate(model, envs, frames, hashes, "normal")
