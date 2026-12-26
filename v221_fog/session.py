"""D03 training state. Call save only after tick has completed."""
from pathlib import Path
import torch
from v22_fog import replay_checkpoint as checkpoint
from .batch import ChoiceBatch
from .policy import JointPPO


class Session:
    def __init__(self, cfg, seed=42, lanes=16, device="cpu", mode="learned"):
        self.identity = dict(schema="D03/1", config=cfg.to_json(), seed=seed, lanes=lanes,
                             device=str(torch.device(device)), mode=mode, initial_query=True,
                             torch=str(torch.__version__), algo="joint-PPO")
        self.batch = ChoiceBatch(cfg, seed, lanes)
        self.learner = JointPPO(cfg, seed, device, lanes, mode)
        self.steps = 0
        self.ready = True

    def tick(self):
        if not self.ready:
            raise RuntimeError("incomplete tick")
        self.ready = False
        result = self.batch.tick(self.learner, self.steps)
        self.steps += self.learner.lanes
        self.ready = True
        return result

    def snapshot(self):
        if not self.ready:
            raise RuntimeError("incomplete tick")
        return dict(steps=self.steps, batch=self.batch.snapshot(),
                    learner=self.learner.snapshot(), rng=checkpoint.rng_state())

    def save(self, folder):
        return checkpoint.save(Path(folder), self.identity, self.snapshot())

    def resume(self, folder):
        if self.steps or not self.ready:
            raise RuntimeError("restore into a fresh session")
        state, source = checkpoint.restore(Path(folder), self.identity)
        self.ready = False
        steps = state["steps"]
        if type(steps) is not int or steps < 0 or steps % self.learner.lanes:
            raise ValueError("invalid tick boundary")
        self.batch.restore(state["batch"])
        self.learner.restore(state["learner"], steps)
        checkpoint.restore_rng(state["rng"])
        self.steps = steps
        self.ready = True
        return source
