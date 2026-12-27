"""E82 parameter-free normalization. Separate training and update identities."""
from .zero_head import ZeroPolicy, ZeroUpdate, ZeroLearner, ZeroJob, ARFlights, torch


class NormPolicy(ZeroPolicy):
    def __init__(self):
        super().__init__()
        self.trunk.insert(2,torch.nn.LayerNorm(128,eps=1e-5,elementwise_affine=False))
        # Reject raw strict loads of an unnormalized actor with identical parameters.
        self.register_buffer("pre_tanh_norm_v1",torch.ones(1))


class NormUpdate(ZeroUpdate):
    policy_cls=NormPolicy
    schema="D04/norm-update/1"


class NormLearner(ZeroLearner):
    update_cls=NormUpdate


class NormJob(ZeroJob):
    def identity(self):
        return dict(super().identity(),schema="D04/norm-flight/1",norm_eps=1e-5)

    def components(self):
        if not self.quick or self.device!="cuda" or self.lanes!=16 or self.algo!="PPO":
            raise ValueError("unsupported pilot")
        return ARFlights(self),NormLearner(self)
