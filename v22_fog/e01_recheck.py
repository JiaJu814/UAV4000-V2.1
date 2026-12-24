"""Standalone V2.1-E01 CPU recheck. No dimension or radius globals are changed."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import SpooledTemporaryFile
from zipfile import ZipFile
import shutil

import numpy as np
import torch
from torch import nn

from uav_cont import UAVContEnv
from uav_cont.maps import make_map
from uav_cont.training_config import ContinuousTrainConfig
from uav_runtime.learners import BatchedPPO
from v21_final.training import feature_state, rotation as rotate
from .metrics import summarize

# experiments/V2.1/E01_colab_gpu/report.md, local archive table
SHA256 = "88ee8223e1a39337db7af34bc445bd9bac3dea1280bc6d9a201dd834501297d0"
ARCHIVE = Path("outputs/E01/run01/snapshots.zip")
MAP_IDS = range(3000, 3020)
LEGACY = ContinuousTrainConfig(steps=20000, eval_every=10000)


def members():
    for algo in ("PPO", "SAC"):
        for device, lanes in (("cpu", 1), ("cuda", 1), ("cuda", 8), ("cuda", 16)):
            identity = dict(schema=1, task="v21_full_frame_dense", algo=algo, device=device,
                            lanes=lanes, seed=42, drone="M3E", radius_m=40,
                            config=json.loads(json.dumps(asdict(LEGACY))))
            for file, step in (("previous.pt", 10000), ("resume.pt", 20000)):
                yield f"{algo}-{device}-{lanes}/{file}", identity, step


class LegacyActor(nn.Module):
    """State dict keys and trunk match uav_cont.agents.networks at OBS_DIM=76."""
    def __init__(self, algo):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(76, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.mean = nn.Linear(256, 2)
        self.log_std = nn.Parameter(torch.zeros(2)) if algo == "PPO" else nn.Linear(256, 2)

    def forward(self, x):
        x = x.clone()
        x[..., 4:64] *= 20 ** -.5
        return self.mean(self.body(x)).tanh()


def parse_actor(state, identity, step):
    if state["identity"] != identity or state["steps"] != step:
        raise ValueError("unexpected V2.1 job identity or step")
    model = LegacyActor(identity["algo"])
    model.load_state_dict(state["parts"]["actor"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite archived weights")
    return model.eval().requires_grad_(False)


def archived_actors(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("snapshots.zip SHA-256 differs from E01 report")
        stream.seek(0)
        with ZipFile(stream) as archive:
            names = archive.namelist()
            if any(names.count(name) != 1 for name, _, _ in members()):
                raise ValueError("missing or duplicate main snapshot")
            for name, identity, step in members():
                with archive.open(name) as src, SpooledTemporaryFile(max_size=8 << 20) as dest:
                    shutil.copyfileobj(src, dest, length=1 << 20)
                    dest.seek(0)
                    state = torch.load(dest, map_location="cpu", weights_only=True)
                    actor = parse_actor(state, identity, step)
                    del state
                yield name, step, actor


@torch.no_grad()
def episode(actor, seed):
    if seed not in MAP_IDS:
        raise ValueError("E01 original development maps only")
    # The old constructor checks a whitelist. All physics and observations use
    # the instance radius at reset/step, so no env_for() or init_dim() is needed.
    env = UAVContEnv("DJI M3E", seed=42, map_mode="continuous")
    env.radius = 40.
    obs, _ = env.reset(seed=seed, targets=make_map(seed))
    approach = duration = reward = 0.
    walls = 0
    while not env.done:
        features = feature_state(env, obs, env.radius)
        local = actor(torch.from_numpy(features).unsqueeze(0))[0].numpy()
        action = rotate(obs, local)
        ids = np.flatnonzero(env.mask)
        if len(ids):
            distances = np.linalg.norm(env.targets[ids] - env.pos, axis=1)
            j = int(distances.argmin())
            d = distances[j]
            target = env.targets[ids[j]]
        obs, r, _, trunc, info = env.step(action)
        if len(ids) and d > 100.:
            approach += float(d - np.linalg.norm(target - env.pos))
            duration += env.dt
        reward += float(r)
        walls += int(info["hit_wall"])
    full = not env.mask.any()
    success = bool(info["success"])
    reason = ("success" if success else "timeout" if trunc else
              "landing_energy" if env.landing else "energy")
    failure = None if success else ("no_safe_return" if full else "incomplete_service")
    return dict(map_seed=seed, success=success, full=full, failure=failure, reason=reason,
                collected_nodes=info["collected_nodes"], service_fraction=info["service_fraction"],
                approach_m=approach, approach_s=duration, total_energy_j=info["total_energy_J"],
                steps=env.steps, distance_m=env.distance_m, rx_s=env.rx_s, walls=walls,
                r_eval=reward, elapsed_s=info["elapsed_s"], hover_s=env.hover_s)


def recheck(path):
    for member, step, actor in archived_actors(path):
        rows = [episode(actor, seed) for seed in MAP_IDS]
        yield dict(member=member, steps=step, drone="M3E", radius_m=40, features=76,
                   metrics=summarize(rows), rows=rows)


def _reference(r, v, done, tail):
    out = np.zeros_like(v)
    carry = 0.
    for t in reversed(range(len(r))):
        if done[t]:
            carry = r[t] - v[t]
        else:
            carry = r[t] - v[t] + LEGACY.gamma * (tail + LEGACY.gae_lambda * carry)
        out[t] = carry
        tail = v[t]
    return out


def gae_check():
    """Contiguous pieces from one fixed trace. Bootstrap with V at each cut."""
    from .learners import gae
    # Exercise the historical method directly without creating an optimizer.
    legacy = object.__new__(BatchedPPO)
    legacy.cfg = LEGACY
    rng = np.random.default_rng(210)
    r = rng.normal(0, .1, 2000)
    v = rng.normal(0, .1, 2001)
    done = np.zeros(2000, bool)
    done[[47, 124, 508, 599, 1127, 1660, 1888]] = True
    whole = _reference(r, v[:-1], done, v[-1])
    report = {}
    for length in (125, 250, 2000):
        rewards, values, masks = [x.reshape(-1, length).T for x in (r, v[:-1], done)]
        tails = v[length::length]
        ref = np.stack([_reference(*lane) for lane in zip(
            rewards.T, values.T, masks.T, tails)], axis=1)
        old = legacy._gae(rewards, values, masks, tails)
        new = gae(*(torch.from_numpy(x) for x in (rewards, values, masks, tails)))
        errors = {}
        for key, pair in (("v21", old), ("v22", new)):
            errors[key] = max(float(np.abs(np.asarray(x).reshape(ref.shape) - y).max())
                              for x, y in zip(pair, (ref, ref + values)))
        if not all(error < 1e-6 for error in errors.values()):
            raise AssertionError(errors)
        bias = np.abs(ref.T.reshape(-1) - whole)
        report[length] = dict(implementation_max_abs=errors, cut_mean_abs=float(bias.mean()),
                              cut_max_abs=float(bias.max()))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--gae", action="store_true")
    args = parser.parse_args(argv)
    if args.gae:
        print(json.dumps(gae_check(), allow_nan=False))
    if args.zip or not args.gae:
        torch.set_num_threads(1)
        for result in recheck(args.zip or ARCHIVE):
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
