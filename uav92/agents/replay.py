import numpy as np

class Replay:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.buf = [None] * capacity
        self.pos = 0
        self.size = 0

    def __len__(self):
        return self.size

    def add(self, s, a, r, ns, terminated, truncated):
        self.buf[self.pos] = (np.array(s, copy=True), a, r, np.array(ns, copy=True), terminated, truncated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.choice(self.size, size=n, replace=False)
        items = [self.buf[i] for i in idx]
        s, a, r, ns, t, tr = zip(*items)
        return (np.stack(s), np.array(a), np.array(r), np.stack(ns), np.array(t), np.array(tr))
