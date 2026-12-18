"""Shared neural network blocks for Step 1 continuous RL agents (all use 1/sqrt(20) StateTrunk)."""
import torch
from torch import nn
from torch.distributions import Normal
from ..config import OBS_DIM, N_TARGETS


class StateTrunk(nn.Sequential):
    def forward(self, states):
        x = _encode_state(states).clone()
        x[..., 4:64] *= N_TARGETS ** -0.5
        return super().forward(x)


def trunk():
    return StateTrunk(nn.Linear(OBS_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())


def _encode_state(states: torch.Tensor) -> torch.Tensor:
    if states.shape[-1] != OBS_DIM:
        raise ValueError(f"Expected {OBS_DIM} features, got {states.shape[-1]}")
    return states


class DeterministicActor(nn.Module):
    """Tanh-bounded deterministic actor for TD3 and DDPG."""
    def __init__(self, action_dim: int = 2):
        super().__init__()
        self.body = trunk()
        self.head = nn.Linear(256, action_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(self.body(_encode_state(states))))


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian policy for SAC with exact log-prob Jacobian correction."""
    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, action_dim: int = 2):
        super().__init__()
        self.body = trunk()
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)

    def forward(self, states: torch.Tensor):
        h = self.body(_encode_state(states))
        mu = self.mean(h)
        log_std = torch.clamp(self.log_std(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def sample(self, states: torch.Tensor):
        mu, log_std = self(states)
        std = log_std.exp()
        dist = Normal(mu, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1), torch.tanh(mu)


class GaussianActor(nn.Module):
    """Diagonal Gaussian policy with state-independent log_std for PPO and A2C."""
    def __init__(self, action_dim: int = 2):
        super().__init__()
        self.body = trunk()
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def dist(self, states: torch.Tensor) -> Normal:
        mu = torch.tanh(self.mean(self.body(_encode_state(states))))
        std = torch.clamp(self.log_std, -3.0, 1.0).exp().expand_as(mu)
        return Normal(mu, std)


class QCritic(nn.Module):
    """State-action Q(s, a) critic using 1/sqrt(20) scaled state trunk concatenated with action."""
    def __init__(self, action_dim: int = 2):
        super().__init__()
        self.state_scale = StateTrunk()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        s = self.state_scale(_encode_state(states))
        return self.net(torch.cat([s, actions], dim=-1)).squeeze(-1)


class ValueCritic(nn.Sequential):
    """State value V(s) critic for PPO and A2C."""
    def __init__(self):
        super().__init__(trunk(), nn.Linear(256, 1))


class DiscreteQNet(nn.Sequential):
    """Discrete-direction Q network (e.g. 8 or 16 directions) for DQN/DoubleDQN baseline."""
    def __init__(self, n_actions: int = 8):
        super().__init__(trunk(), nn.Linear(256, n_actions))
