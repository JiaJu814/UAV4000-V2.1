"""Independent world-frame networks. Inputs are raw, unscaled rollout frames."""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .observation import mlp_input
from .position_encoding import cnn_input


def weight_hash(module):
    digest = hashlib.sha256()
    for key, tensor in sorted(module.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def channel_input(vec, cov, cfg, intervention="normal"):
    image = cnn_input(vec[..., :85], cov, cfg)
    if intervention == "zero":
        image[:, 1].zero_()
    elif intervention == "shuffle":
        if len(vec) < 2:
            raise ValueError("shuffle requires multiple maps")
        image[:, 1] = image[:, 1].roll(1, 0)
    elif intervention != "normal":
        raise ValueError("unknown channel intervention")
    return image


class Encoder(nn.Module):
    def __init__(self, cfg, with_action=False):
        super().__init__()
        self.cfg = cfg
        self.with_action = with_action
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 8, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(400, 64), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(85, 128), nn.ReLU())
        if cfg.world.obs_dim == 99:
            layer = self.mlp[0]
            layer.weight = nn.Parameter(F.pad(layer.weight.detach(), (0,14)))
            layer.in_features = 99
        self.fusion = nn.Sequential(nn.Linear(194 if with_action else 192, 256), nn.ReLU())

    def forward(self, vec, cov, action=None, intervention="normal"):
        shape = vec.shape[:-1]
        if vec.shape[-1] != self.cfg.world.obs_dim or cov.shape != (*shape, 40, 40):
            raise ValueError("mismatched vector and coverage axes")
        flat = vec.reshape(-1, self.cfg.world.obs_dim)
        image = channel_input(flat, cov.reshape(-1, 40, 40), self.cfg, intervention)
        features = [self.mlp(mlp_input(flat)), self.cnn(image)]
        if self.with_action:
            if action is None or action.shape != (*shape, 2):
                raise ValueError("Q requires an action for each frame")
            features.append(action.reshape(-1, 2))
        return self.fusion(torch.cat(features, -1)).reshape(*shape, 256)

    def gradient_ratio(self):
        grad = self.cnn[0].weight.grad
        if grad is None:
            return None
        a, b = torch.linalg.vector_norm(grad, dim=(0, 2, 3)).tolist()
        return b / a if a else None

    @torch.no_grad()
    def activation_variance(self, vec, cov):
        image = cnn_input(vec[..., :85], cov, self.cfg)
        layer = self.cnn[0]
        return [F.conv2d(image[:, i:i+1], layer.weight[:, i:i+1],
                         stride=2, padding=1).var(unbiased=False).item() for i in (0, 1)]


class Actor(nn.Module):
    def __init__(self, cfg, algo):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.mean = nn.Linear(256, 2)
        self.algo = algo
        if algo == "PPO":
            self.log_std = nn.Parameter(torch.full((2,), cfg.network.ppo_log_std))
        elif algo == "SAC":
            self.log_std = nn.Linear(256, 2)
        else:
            raise ValueError(algo)

    def forward(self, vec, cov, intervention="normal"):
        """Deterministic action, also used for frozen CPU validation."""
        return self.mean(self.encoder(vec, cov, intervention=intervention)).tanh()

    def dist(self, vec, cov):
        cfg = self.encoder.cfg.network
        h = self.encoder(vec, cov)
        mu = self.mean(h)
        if self.algo == "PPO":
            return Normal(mu.tanh(), self.log_std.clamp(*cfg.ppo_clamp).exp())
        return Normal(mu, self.log_std(h).clamp(*cfg.sac_clamp).exp())

    def sample(self, vec, cov):
        dist = self.dist(vec, cov)
        if self.algo == "PPO":
            draw = dist.sample()
            return draw, dist.log_prob(draw).sum(-1)
        z = dist.rsample()
        # Stable log(1 - tanh(z)^2), including saturated actions.
        jac = 2 * (math.log(2.) - z - F.softplus(-2 * z))
        return z.tanh(), (dist.log_prob(z) - jac).sum(-1)


class Critic(nn.Module):
    def __init__(self, cfg, *, q=False):
        super().__init__()
        self.encoder = Encoder(cfg, with_action=q)
        self.head = nn.Linear(256, 1)

    def forward(self, vec, cov, action=None):
        return self.head(self.encoder(vec, cov, action)).squeeze(-1)
