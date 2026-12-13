from torch import nn


def trunk():
    return nn.Sequential(
        nn.Linear(64, 256),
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
