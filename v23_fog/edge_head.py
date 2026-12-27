"""Zero-initialized learned correction, public self position only."""
from .ar_job import ARJob, ARFlights, ARLearner
from .ar_update import ARPolicy, ARUpdate, torch


def proximity(own):
    xy=own[...,:2]
    d=torch.stack((xy[...,0],1-xy[...,0],xy[...,1],1-xy[...,1]),dim=-1)
    return (1-d*(4000./600.)).clamp(0.,1.)


class EdgePolicy(ARPolicy):
    def __init__(self):
        super().__init__()
        self.edge=torch.nn.Parameter(torch.zeros(2,4))

    def forward(self,x):
        mu,ls,value=super().forward(x)
        return mu+torch.nn.functional.linear(proximity(x.own),self.edge),ls,value


class EdgeUpdate(ARUpdate):
    policy_cls=EdgePolicy
    schema="D04/edge-update/1"


class EdgeLearner(ARLearner):
    update_cls=EdgeUpdate


class EdgeJob(ARJob):
    def identity(self):
        return dict(super().identity(),schema="D04/edge-flight/1",edge_width_m=600)

    def components(self):
        if not self.quick or self.device!="cuda" or self.lanes!=16 or self.algo!="PPO":
            raise ValueError("unsupported pilot")
        return ARFlights(self),EdgeLearner(self)

