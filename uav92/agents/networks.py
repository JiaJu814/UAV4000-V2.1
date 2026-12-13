from torch import nn


from ..config import N_TARGETS


class StateTrunk(nn.Sequential):
    """Replay and rollouts hold raw states. Each forward scales exactly once."""
    def forward(self, states):
        if states.shape[-1] != 66:
            raise ValueError("Expected 66 features per UAV observation")
        x = states.clone()
        x[..., 4:64] *= N_TARGETS ** -0.5
        return super().forward(x)


def trunk():
    return StateTrunk(
        nn.Linear(66, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
    )


class QNet(nn.Sequential):
    def __init__(self):
        super().__init__(trunk(), nn.Linear(256, 4))


class DuelingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = trunk()
        self.value = nn.Linear(256, 1)
        self.advantage = nn.Linear(256, 4)

    def forward(self, x):
        h = self.body(x)
        v = self.value(h)
        a = self.advantage(h)
        return v + a - a.mean(dim=-1, keepdim=True)


class Actor(nn.Sequential):
    def __init__(self):
        super().__init__(trunk(), nn.Linear(256, 4))


class Critic(nn.Sequential):
    def __init__(self):
        super().__init__(trunk(), nn.Linear(256, 1))
