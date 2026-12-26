"""D03 joint policy. Only a realized distance opportunity consumes the bit."""
import torch
from torch import nn
from torch.distributions import Normal, Bernoulli
from torch.nn import functional as F
from v22_fog.learners import PPO, _optimize

MODES = ("learned", "always", "skip")


def distributions(actor, vec, cov):
    h = actor.encoder(vec, cov)
    clamp = actor.encoder.cfg.network.ppo_clamp
    move = Normal(actor.mean(h).tanh(), actor.log_std.clamp(*clamp).exp())
    query = Bernoulli(logits=actor.query(h).squeeze(-1))
    return move, query


def likelihood(move, query, packed):
    velocity, bit, use = packed[:, :2], packed[:, 2], packed[:, 3]
    return (move.log_prob(velocity).sum(-1) + use * query.log_prob(bit),
            move.entropy().sum(-1) + use * query.entropy())


class JointPPO(PPO):
    def __init__(self, cfg, seed, device="cpu", lanes=16, mode="learned"):
        if mode not in MODES or cfg.world.obs_dim != 85:
            raise ValueError("unsupported D03 mode or observation")
        super().__init__(cfg, seed, device, lanes)
        self.mode = mode
        # Do not perturb the velocity RNG stream in fixed-policy controls.
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(self.actor.mean.in_features, 1)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        self.actor.query = head.to(self.device)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params, lr=self.cfg.ppo_lr)
        self.bit_rng = torch.Generator().manual_seed(seed + 221)

    @torch.no_grad()
    def decide(self, frame, deterministic=False):
        vec, cov = self.tensors(frame)
        move, query = distributions(self.actor, vec, cov)
        a = move.mean if deterministic else move.sample()
        p = query.probs.cpu()
        if self.mode != "learned":
            ask = torch.full_like(p, self.mode == "always", dtype=torch.bool)
        elif deterministic:
            ask = p >= .5
        else:
            ask = torch.rand(p.shape, generator=self.bit_rng) < p
        return (a.cpu(), ask, p, move.log_prob(a).sum(-1).cpu(),
                query.log_prob(ask.to(a)).cpu(), self.critic(vec, cov).cpu())

    def act(self, frame, steps):
        raise RuntimeError("D03 requires a decision-aware batch")

    def update(self, vec, cov, action, old_logp, adv, ret):
        c = self.cfg
        logp, entropy = likelihood(*distributions(self.actor, vec, cov), action)
        ratio = (logp - old_logp).exp()
        clipped = ratio.clamp(1-c.clip_range, 1+c.clip_range)
        loss = (-torch.minimum(ratio*adv, clipped*adv).mean()
                + c.vf_coef*F.mse_loss(self.critic(vec, cov), ret)
                - c.ent_coef*entropy.mean())
        _optimize(self.opt, loss, self.params, c.ppo_grad_norm)
        self.updates += 1
        return loss.item()

    def buffer_state(self):
        return dict(pending=list(self.pending), bit_rng=self.bit_rng.get_state())

    def load_buffer(self, state, steps):
        super().load_buffer(state, steps)
        self.bit_rng.set_state(state["bit_rng"])
        for vec, cov, packed, logp, values, reward, done in self.pending:
            if (packed.shape != (self.lanes, 4)
                    or not ((packed[:, 2:] == 0) | (packed[:, 2:] == 1)).all()
                    or (self.mode != "learned" and packed[:, 3].any())
                    or not all(torch.isfinite(t).all() for t in
                               (vec, cov, packed, logp, values, reward, done))):
                raise ValueError("invalid D03 rollout")
