"""Unified hyperparameter configuration for Step 1 continuous + discrete baseline RL algorithms."""
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ContinuousTrainConfig:
    # Shared schedule
    steps: int = 40000
    eval_every: int = 10000
    seeds: Tuple[int, ...] = (42, 43, 44)
    gamma: float = 0.99

    # Off-policy continuous (SAC / TD3 / DDPG)
    buffer_size: int = 100000
    warmup: int = 10000
    batch_size: int = 256
    train_freq: int = 2
    actor_lr: float = 0.0003
    critic_lr: float = 0.0003
    alpha_lr: float = 0.0003
    tau: float = 0.005
    expl_noise: float = 0.1
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    grad_norm: float = 10.0

    # On-policy continuous (PPO / A2C)
    ppo_lr: float = 0.0003
    rollout_size: int = 2000
    mini_batch_size: int = 100
    update_epochs: int = 5
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    ppo_grad_norm: float = 0.5
    a2c_rollout_size: int = 200

    # Discrete baseline on continuous plane (8/16-direction DQN / DoubleDQN)
    discrete_dirs: int = 8
    q_lr: float = 0.0001
    q_batch_size: int = 1024
    q_train_freq: int = 4
    target_every: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    decay_steps: int = 200000
    q_persistence: int = 8

    def validate(self) -> None:
        if min(self.steps, self.eval_every, self.train_freq, self.rollout_size,
               self.mini_batch_size, self.update_epochs, self.a2c_rollout_size) <= 0:
            raise ValueError("positive training intervals required")
        if self.steps % self.eval_every != 0:
            raise ValueError("steps must be divisible by eval_every")
        if self.eval_every % self.rollout_size != 0:
            raise ValueError("eval_every must align with PPO rollout boundaries")
        if self.rollout_size % self.mini_batch_size != 0:
            raise ValueError("rollout_size must be divisible by mini_batch_size")
        if self.eval_every % self.a2c_rollout_size != 0:
            raise ValueError("eval_every must align with A2C rollout boundaries")
