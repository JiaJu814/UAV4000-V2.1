from torch import nn
from .observation import encode_direction


class DirectionQNet(nn.Sequential):
    """Only the input width changes; hidden layers and output match QNet."""
    def __init__(self):
        super().__init__(nn.Sequential(nn.Linear(66, 256), nn.ReLU(),
                                      nn.Linear(256, 256), nn.ReLU()),
                         nn.Linear(256, 4))
