"""Axis-interpolated policy with initially neutral mean and unchanged variance."""
from .axis_head import AxisPolicy, AxisUpdate, AxisLearner, ARJob, ARFlights, torch


class ZeroPolicy(AxisPolicy):
    def __init__(self):
        super().__init__()
        with torch.no_grad():
            for head in (self.mean,self.far):
                head.weight.zero_()
                head.bias.zero_()


class ZeroUpdate(AxisUpdate):
    policy_cls=ZeroPolicy
    schema="D04/zero-update/1"


class ZeroLearner(AxisLearner):
    update_cls=ZeroUpdate


class ZeroJob(ARJob):
    def identity(self):
        return dict(super().identity(),schema="D04/zero-flight/1")

    def components(self):
        if not self.quick or self.device!="cuda" or self.lanes!=16 or self.algo!="PPO":
            raise ValueError("unsupported pilot")
        return ARFlights(self),ZeroLearner(self)
