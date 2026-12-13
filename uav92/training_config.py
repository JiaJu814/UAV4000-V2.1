from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class TrainConfig:
    steps: int = 500000
    eval_every: int = 10000
    seeds: Tuple[int, ...] = (42, 43, 44)
    gamma: float = 0.99
    q_lr: float = 0.0001
    buffer_size: int = 100000
    batch_size: int = 256
    warmup: int = 10000
    train_freq: int = 4
    target_every: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    decay_steps: int = 200000
    q_grad_norm: float = 10.0
    ppo_lr: float = 0.0003
    rollout_size: int = 2000
    mini_batch_size: int = 100
    update_epochs: int = 5
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    ppo_grad_norm: float = 0.5

    def validate(self) -> None:
        if min(self.steps, self.eval_every, self.train_freq, self.target_every,
               self.rollout_size, self.mini_batch_size, self.update_epochs) <= 0:
            raise ValueError("positive training intervals required")
        if self.eval_every % self.rollout_size:
            raise ValueError("evaluation must align with rollout boundaries")
        if self.steps % self.eval_every != 0:
            raise ValueError("steps must be divisible by eval_every")
        if self.rollout_size % self.mini_batch_size != 0:
            raise ValueError("rollout_size must be divisible by mini_batch_size")
        if self.steps % self.train_freq != 0:
            raise ValueError("steps must be divisible by train_freq")
        if self.steps % self.target_every != 0:
            raise ValueError("steps must be divisible by target_every")
