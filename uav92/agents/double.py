from .dqn import DQN


class DoubleDQN(DQN):
    def next_value(self, ns):
        a = self.online(ns).argmax(dim=1)
        return self.target(ns).gather(1, a.unsqueeze(1)).squeeze(1)
