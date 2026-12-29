"""E140. No simulator, map identity, reward or evaluator enters the controller."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .encoder import Batch, Encoder, pack
from .track137 import approach
from .track139 import Tracker
from .update import gae

DOC = Path(__file__).resolve().parents[1] / "experiments/V2.3/E140_c1rl"
CFG = json.loads((DOC / "config.yaml").read_text(encoding="utf8"))


def inputs(frames, controls, device):
    batch = pack(frames)
    # Keep the existing service normalization and padding checks, drop all radio fields.
    batch.nodes[..., 2:] = 0
    extras = []
    for frame, ctrl in zip(frames, controls, strict=True):
        d, ack = frame.service.astype(float).T
        extras.append([np.maximum(d-ack, 0).sum()/100,
                       np.maximum(ack-ctrl.last, 0).sum()/2.5,
                       (d > 0).mean(), 1-float(frame.own[5])/1500])
    return (*[x.to(device) for x in batch],
            torch.tensor(extras, dtype=torch.float32, device=device))


class Control(Tracker):
    def __init__(self, path):
        super().__init__("C3", *path)

    def decide(self, frame, z):
        if not math.isfinite(z):
            raise ValueError("nonfinite latent")
        action, mode = super().step(frame)
        if mode not in ("scan", "track") or self.leg not in CFG["legs"]:
            return action, mode
        start, target = self.points[self.leg-1:self.leg+1]
        axis = (target-start)/np.linalg.norm(target-start)
        own = frame.own.astype(float)
        speed = float(own[2:4] @ axis)
        length = float((target-own[:2]) @ axis)
        suffix = 556-self.ends[self.leg]+max(4, math.ceil(length/42.5))+4
        if (speed < CFG["min_speed"] or length <= CFG["guard_m"]
                or not self.room(suffix+CFG["margin_steps"], int(own[5]/2.5), own[4])):
            return action, mode
        if mode == "scan":
            self.j -= 1  # Undo the unused nominal command, including on the first leg tick.
        self.altered = True
        cap = CFG["speed_mid"]+CFG["speed_range"]*math.tanh(z)
        return axis*(approach(length, speed, cap)/20), "rl"

    def state(self):
        # Fixed sweep arrays are rebuilt. C3 never calls the B+ progress object.
        return {k: v for k, v in vars(self).items()
                if k not in ("points", "actions", "pos", "ends", "progress", "complete", "group")}

    def restore(self, state):
        if (state.keys() != self.state().keys() or state["home"] is not None
                or not 1 <= state["leg"] <= len(self.points) or not 0 <= state["waits"] <= 40):
            raise ValueError("invalid C3 state")
        vars(self).update(state)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        width = CFG["width"]
        self.trunk = nn.Sequential(nn.Linear(CFG["encoder"]+CFG["extra"], width), nn.Tanh())
        self.mean = nn.Linear(width, 1)
        self.value = nn.Linear(width, 1)
        self.log_std = nn.Parameter(torch.tensor(CFG["log_std"]))

    def forward(self, x):
        h = self.trunk(torch.cat((self.encoder(Batch(*x[:3])), x[3]), 1))
        return self.mean(h).flatten(), self.log_std.clamp(*CFG["log_bounds"]), self.value(h).flatten()

    @torch.no_grad()
    def act(self, x, sample=False):
        mu, ls, v = self(x)
        z = mu + ls.exp()*torch.randn_like(mu) if sample else mu
        return z, logp(z, mu, ls), v


def logp(z, mu, ls):
    # Same deterministic bounded transform for both policies, Jacobian cancels.
    return -.5*((z-mu)*(-ls).exp()).square()-ls-.5*math.log(2*math.pi)


def update(model, opt, rows, last, batch):
    """Time-major roll, with policy gradients masked during C3 takeover."""
    *obs, z, old, v, reward, term, trunc, mask = map(torch.stack, zip(*rows, strict=True))
    adv, target = gae(reward, torch.cat((v, last[None])), term, trunc)
    *obs, z, old, adv, target, mask = [t.flatten(0, 1) for t in (*obs, z, old, adv, target, mask)]
    if not all(torch.isfinite(t).all() for t in (*obs, z, old, adv, target)):
        raise ValueError("nonfinite rollout")
    active = adv[mask]
    if active.numel():
        adv = (adv-active.mean())/(active.std(unbiased=False)+1e-8)
    before = model.mean.weight.detach().clone()
    stats = []
    for _ in range(CFG["epochs"]):
        for ids in torch.randperm(len(z), device=z.device).split(batch):
            mu, ls, value = model(tuple(x[ids] for x in obs))
            ratio = (logp(z[ids], mu, ls)-old[ids]).exp()
            clipped = ratio.clamp(1-CFG["clip"], 1+CFG["clip"])
            chosen = mask[ids]
            surrogate = torch.minimum(ratio*adv[ids], clipped*adv[ids])
            entropy = ls+.5*math.log(2*math.pi*math.e)
            policy = -(chosen*surrogate).sum()/chosen.sum().clamp_min(1)
            critic = (value-target[ids]).square().mean()
            loss = policy+CFG["value_coef"]*critic-CFG["entropy_coef"]*entropy*chosen.any()
            if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
                raise FloatingPointError("nonfinite PPO")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"], error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([loss.detach(), policy.detach(), critic.detach(), norm]))
    if not torch.isfinite(torch.cat([p.detach().flatten() for p in model.parameters()])).all():
        raise FloatingPointError("nonfinite weights")
    loss, policy, critic, grad = torch.stack(stats).mean(0).tolist()
    caps = CFG["speed_mid"]+CFG["speed_range"]*z[mask].tanh()
    return dict(loss=loss, policy_loss=policy, value_mse=critic, grad_norm=grad,
                mean_head_delta=float((model.mean.weight.detach()-before).norm()),
                reward_mean=float(reward.mean()), rl_steps=caps.numel(),
                cap_mean=float(caps.mean()) if caps.numel() else None,
                cap_sd=float(caps.std(unbiased=False)) if caps.numel() else None,
                log_std=float(model.log_std.detach().clamp(*CFG["log_bounds"])), updates=len(stats))
