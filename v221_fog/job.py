"""Queue adapter and deterministic evaluation for D03 only."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from v22_fog.batch import stack_frames
from v22_fog.fog_env import FogEnv
from v22_fog.maps import MapRegistry, require_open, seed_range
from v22_fog.metrics import summarize
from v22_fog.networks import weight_hash
from v22_fog.replay_checkpoint import isolated_rng
from v22_fog.runner import Job
from .batch import ChoiceBatch
from .opportunity import Opportunity
from .policy import JointPPO, MODES, distributions


class RunnerBatch(ChoiceBatch):
    def tick(self, learner, steps):
        loss, episodes, _ = super().tick(learner, steps)
        return loss, episodes


@dataclass(frozen=True)
class ChoiceJob(Job):
    choice: str = "learned"

    def __post_init__(self):
        super().__post_init__()
        if (self.algo != "PPO" or self.choice not in MODES or self.cfg.world.obs_dim != 85
                or self.cfg.world.assistance != "none" or self.diagnostics):
            raise ValueError("unsupported D03 job")

    def identity(self):
        return dict(super().identity(), schema="D03/runner/1", choice=self.choice,
                    initial_query=True, torch=str(torch.__version__))

    def components(self):
        return (RunnerBatch(self.cfg, self.seed, self.lanes),
                JointPPO(self.cfg, self.seed, self.device, self.lanes, self.choice))

    def evaluate(self, learner, flights, steps):
        return dict(validate(learner.actor, self.choice, seed_range("dev"),
                             flights.registry), steps=steps)

    @property
    def save_motion(self):
        return True


@torch.no_grad()
def validate(actor, mode, ids, registry=None):
    seeds = [require_open(seed, "dev") for seed in ids]
    if mode not in MODES or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("invalid D03 evaluation")
    with isolated_rng():
        model = deepcopy(actor).cpu().eval()
        registry = registry if registry is not None else MapRegistry()
        envs = [FogEnv(model.encoder.cfg, split="dev", registry=registry, audit=True)
                for _ in seeds]
        frames = [e.reset(seed=m)[0] for e,m in zip(envs,seeds)]
        for e in envs:
            e.poll = Opportunity()
        paths = [[e.pos.tolist()] for e in envs]
        events = [[] for e in envs]
        rows = [None for e in envs]
        while any(row is None for row in rows):
            velocity, bit = distributions(model, *stack_frames(frames))
            for i, e in enumerate(envs):
                if rows[i] is not None:
                    continue
                p = float(bit.probs[i])
                ask = p >= .5 if mode == "learned" else mode == "always"
                e.poll.choose(ask)
                frames[i], _, term, trunc, info = e.step(velocity.mean[i].numpy())
                paths[i].append(e.pos.tolist())
                if e.poll.used is not None:
                    events[i].append([e.steps, p, int(e.poll.used)])
                if term or trunc:
                    rows[i] = dict(e.stats.finish(info), path_m=paths[i],
                                   map_hashes=registry.manifest[e.map_seed]._asdict(),
                                   opportunities=e.poll.opportunities, skipped=e.poll.skipped,
                                   query_events=events[i], radius_m=e.config.radius_m,
                                   horizon=e.config.horizon, action_delta=0.)
        return dict(rows=rows, metrics=summarize(rows), choice=mode,
                    intervention="normal", actor_sha256=weight_hash(model))
