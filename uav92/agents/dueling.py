from .dqn import DQN
from .networks import DuelingNet


class DuelingDQN(DQN):
    def __init__(self, cfg, seed, device='cpu'):
        super().__init__(cfg, seed, device, net=DuelingNet)
