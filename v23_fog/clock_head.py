"""Hide only direct elapsed time from actor features, preserve critic input."""
from .norm_head import NormPolicy, NormUpdate, NormLearner, NormJob, ARFlights, torch


class ClockPolicy(NormPolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer("actor_no_clock_v1",torch.ones(1))

    def forward(self,x):
        own=x.own.clone()
        own[...,5]=0
        h=self.trunk(x._replace(own=own))
        mu=torch.lerp(self.mean(h),self.far(h),own[...,:2])
        return mu,self.log_std.clamp(-3.,1.),self.value(self.trunk(x)).squeeze(-1)


class ClockUpdate(NormUpdate):
    policy_cls=ClockPolicy
    schema="D04/actor-no-clock-update/1"


class ClockLearner(NormLearner):
    update_cls=ClockUpdate


class ClockJob(NormJob):
    def identity(self):
        return dict(super().identity(),schema="D04/actor-no-clock-flight/1",actor_time=False)

    def components(self):
        if not self.quick or self.device!="cuda" or self.lanes!=16 or self.algo!="PPO":
            raise ValueError("unsupported pilot")
        return ARFlights(self),ClockLearner(self)
