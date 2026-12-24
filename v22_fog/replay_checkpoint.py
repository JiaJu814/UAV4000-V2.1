"""SAC ring and atomic, checksummed weights-only snapshots at tick boundaries."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
import pickle
import random
import zlib

import numpy as np
import torch

from uav_runtime.checkpoint import _plain, _unpack

SCHEMA = "v22_fog/1"


def _bytes_tensor(data):
    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())


class Replay:
    """CPU ring. Only sampled, independent copies are moved to the learner device."""
    def __init__(self, seed, capacity=100000):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.data = torch.empty((capacity, 175), dtype=torch.float32)
        self.cov_s = torch.empty((capacity, 40, 40), dtype=torch.uint8)
        self.cov_ns = torch.empty_like(self.cov_s)
        self.pos = self.size = 0

    def add(self, frame, next_frame, action, reward, done, truncated):
        s, cov = frame
        ns, ncov = next_frame
        n = len(s)
        if not 0 < n <= self.capacity:
            raise ValueError("invalid write size")
        if (s.shape != (n, 85) or ns.shape != s.shape or action.shape != (n, 2)
                or cov.shape != (n, 40, 40) or ncov.shape != cov.shape
                or cov.dtype != torch.uint8 or ncov.dtype != torch.uint8
                or any(t.shape != (n,) for t in (reward, done, truncated))
                or (truncated.bool() & ~done.bool()).any()):
            raise ValueError("inconsistent transition")
        rows = torch.cat((s, ns, action, reward[:, None], done[:, None],
                          truncated[:, None]), dim=1).detach().cpu().float()
        ids = (torch.arange(n) + self.pos) % self.capacity
        self.data[ids] = rows
        self.cov_s[ids] = cov.cpu()
        self.cov_ns[ids] = ncov.cpu()
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, count, device="cpu"):
        ids = torch.as_tensor(self.rng.choice(self.size, count, replace=False), dtype=torch.long)
        x = self.data[ids].to(device)
        return ((x[:, :85], self.cov_s[ids].to(device)),
                (x[:, 85:170], self.cov_ns[ids].to(device)),
                x[:, 170:172], x[:, 172], x[:, 173], x[:, 174])

    def snapshot(self):
        result = dict(size=self.size, pos=self.pos, capacity=self.capacity,
                      rng=self.rng.bit_generator.state, data=self.data[:self.size].clone())
        for key in ("cov_s", "cov_ns"):
            raw = getattr(self, key)[:self.size].numpy()
            result[key] = _bytes_tensor(zlib.compress(raw.tobytes(), 1))
        return result

    def restore(self, state):
        size, pos = state["size"], state["pos"]
        if (state["capacity"] != self.capacity or not 0 <= size <= self.capacity
                or not 0 <= pos < self.capacity or (size < self.capacity and size != pos)
                or state["data"].shape != (size, 175) or state["data"].dtype != torch.float32):
            raise ValueError("invalid replay layout or cursor")
        self.data[:size].copy_(state["data"])
        for key in ("cov_s", "cov_ns"):
            raw = zlib.decompress(state[key].numpy().tobytes())
            array = np.frombuffer(raw, np.uint8).reshape(size, 40, 40)
            np.copyto(getattr(self, key)[:size].numpy(), array)
        self.rng.bit_generator.state = state["rng"]
        self.size, self.pos = size, pos


def rng_state():
    kind, keys, pos, has, value = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, has, value),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    random.setstate(state["python"])
    kind, keys, pos, has, value = state["numpy"]
    np.random.set_state((kind, np.array(keys, np.uint32), pos, has, value))
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def isolated_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


class Incompatible(ValueError):
    """Never turn a wrong job or legacy file into an implicit warm start."""


class Corrupt(ValueError):
    pass


def _load(source):
    try:
        return torch.load(source, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError, pickle.UnpicklingError, ValueError, IndexError,
            KeyError, TypeError, AttributeError, OverflowError, OSError) as exc:
        raise Corrupt("unreadable snapshot") from exc


def read_file(path, identity, kind="resume"):
    outer = _load(path)
    if not isinstance(outer, dict) or outer.get("schema") != SCHEMA:
        raise Incompatible("unknown or legacy checkpoint")
    try:
        blob = outer["zlib"].numpy().tobytes()
        if hashlib.sha256(blob).hexdigest() != outer["sha256"]:
            raise Corrupt("checksum mismatch")
        packet = _load(io.BytesIO(zlib.decompress(blob)))
    except (KeyError, AttributeError, zlib.error) as exc:
        raise Corrupt("broken payload") from exc
    if packet["kind"] != kind or packet["identity"] != identity:
        raise Incompatible("job configuration or snapshot role mismatch")
    return _unpack(packet["state"])


def restore(folder, identity):
    errors = []
    for name in ("resume.pt", "previous.pt"):
        path = Path(folder) / name
        if path.is_file():
            try:
                return read_file(path, identity), name
            except Corrupt as exc:
                errors.append((name, str(exc)))
    if errors:
        raise Corrupt(str(errors))
    raise FileNotFoundError("no resume or previous snapshot")


def save(folder, identity, state, name="resume.pt"):
    folder = Path(folder)
    numeric = ("12000.pt",) if identity.get("quick") else ("40000.pt", "80000.pt", "160000.pt")
    if name not in ("resume.pt", "best.pt", "final.pt", *numeric):
        raise ValueError("unknown checkpoint name")
    folder.mkdir(parents=True, exist_ok=True)
    kind = "resume" if name == "resume.pt" else "actor"
    dest = folder / name
    tmp = dest.with_suffix(".tmp")
    with io.BytesIO() as buffer:
        torch.save(_plain(dict(identity=identity, kind=kind, state=state)), buffer)
        blob = zlib.compress(buffer.getbuffer(), 1)
    with tmp.open("wb") as stream:
        torch.save(dict(schema=SCHEMA, sha256=hashlib.sha256(blob).hexdigest(),
                        zlib=_bytes_tensor(blob)), stream)
        stream.flush()
        os.fsync(stream.fileno())
    read_file(tmp, identity, kind)
    if kind == "resume" and dest.is_file():
        try:
            read_file(dest, identity)
        except Corrupt:
            pass  # preserve the last good previous.pt during recovery
        else:
            os.replace(dest, folder / "previous.pt")
    os.replace(tmp, dest)
    return dest
