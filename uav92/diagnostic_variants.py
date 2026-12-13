"""Compatibility imports for the earlier diagnostic scripts."""
from .observation import nearest_first
from .agents.dqn import DQN


class PersistentDQN(DQN):
    """Legacy constructor with configurable block length."""
    def __init__(self, cfg, seed, device='cpu', persistence=8, net=None):
        from .agents.networks import QNet
        super().__init__(cfg, seed, device, net=net or QNet, persistence=persistence)
