"""Independent trainable endpoint means. Only public own position gates them."""
from copy import deepcopy
from .ar_job import ARJob, ARFlights, ARLearner
from .ar_update import ARPolicy, ARUpdate, torch


class AxisPolicy(ARPolicy):
    def __init__(self):
        super().__init__()
        self.far=deepcopy(self.mean)

    def forward(self,x):
        h=self.trunk(x)
        mu=torch.lerp(self.mean(h),self.far(h),x.own[...,:2])
        return mu,self.log_std.clamp(-3.,1.),self.value(h).squeeze(-1)


class AxisUpdate(ARUpdate):
    policy_cls=AxisPolicy
    schema="D04/axis-update/1"


class AxisLearner(ARLearner):
    update_cls=AxisUpdate


class AxisJob(ARJob):
    def identity(self):
        return dict(super().identity(),schema="D04/axis-flight/1")

    def components(self):
        if not self.quick or self.device!="cuda" or self.lanes!=16 or self.algo!="PPO":
            raise ValueError("unsupported pilot")
        return ARFlights(self),AxisLearner(self)
