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


class GPUReplay:
    """One packed transfer per transition. Sampling preserves the NumPy RNG stream."""
    width = 66
    columns = 2 * width + 4

    def __init__(self, capacity, seed, device):
        import torch
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.pos = self.size = 0
        self.data = torch.empty((capacity, self.columns), device=device, dtype=torch.float32)
        self.row = np.empty(self.columns, dtype=np.float32)
        self.source = torch.from_numpy(self.row)

    def __len__(self):
        return self.size

    def add(self, s, a, r, ns, terminated, truncated):
        self.row[:66] = s
        self.row[66:132] = ns
        self.row[132:] = a, r, terminated, truncated
        # Blocking copy makes it safe to reuse the host row immediately.
        self.data[self.pos].copy_(self.source)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        import torch
        ids = self.rng.choice(self.size, size=n, replace=False)
        indices = torch.as_tensor(ids, device=self.data.device, dtype=torch.long)
        rows = self.data.index_select(0, indices)
        return (rows[:, :66], rows[:, 132].long(), rows[:, 133], rows[:, 66:132],
                rows[:, 134], rows[:, 135])

    def snapshot(self):
        # Copy only initialized rows, never serialize the unfilled GPU allocation.
        return dict(packed=self.data[:self.size].cpu().contiguous(), size=self.size,
                    pos=self.pos, capacity=self.capacity, rng=self.rng.bit_generator.state)

    @classmethod
    def restore(cls, record, device):
        obj = cls(record["capacity"], 0, device)
        obj.size, obj.pos = record["size"], record["pos"]
        if not (0 <= obj.size <= obj.capacity and 0 <= obj.pos < obj.capacity
                and record["packed"].shape == (obj.size, cls.columns)):
            raise ValueError("Invalid packed replay checkpoint")
        obj.data[:obj.size].copy_(record["packed"])
        obj.rng.bit_generator.state = record["rng"]
        return obj
