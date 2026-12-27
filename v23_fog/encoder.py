"""Permutation invariant, public features only. No target position estimator."""
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from uav_cont.energy import initial_energy
from uav_cont.config import get_spec
from v22_fog.config import WORLD, FogConfig
from .public import Observation

_CFG=FogConfig("bilinear")
_T=_CFG.horizon*WORLD.dt_s
_OWN=np.array([WORLD.span_m]*2+[WORLD.vmax]*2+
              [initial_energy(get_spec(_CFG.drone)),_T,1,WORLD.interval_m,
               WORLD.window_s,WORLD.span_m,WORLD.span_m],np.float32)
_PACKET=np.array([100,WORLD.span_m,WORLD.span_m,_T,1],np.float32)


class Batch(NamedTuple):
    own: torch.Tensor
    nodes: torch.Tensor
    coverage: torch.Tensor


def pack(frames,device="cpu"):
    for f in frames:
        if type(f) is not Observation:
            raise TypeError("expected D04 observation")
        for x,shape,dtype in zip(f,((11,),(20,4,5),(20,2),(40,40)),
                                 (np.float32,)*3+(np.uint8,)):
            if x.shape!=shape or x.dtype!=dtype or not np.isfinite(x).all():
                raise ValueError("invalid feature")
    own,radio,service,cov=map(np.stack,zip(*frames))
    mask=radio[...,4]
    if (np.any((mask!=0)&(mask!=1)) or np.any(np.diff(mask,axis=-1)>0)
            or np.any((service[...,0]>0)!=(mask[...,0]>0))
            or np.any(service<0) or np.any(service[...,1]>service[...,0]+1e-5)
            or np.any(cov>100)):
        raise ValueError("invalid mask or service")
    radio=(radio/_PACKET)*mask[...,None]
    nodes=np.concatenate((service/max(WORLD.service_s),radio.reshape(len(own),20,20)),axis=-1)
    return Batch(*(torch.from_numpy(x).to(device) for x in (own/_OWN,nodes,cov)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(22,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.grid=nn.Sequential(nn.Conv2d(1,8,3,2,1),nn.ReLU(),
                                nn.Conv2d(8,16,3,2,1),nn.ReLU(),
                                nn.Conv2d(16,16,3,2,1),nn.ReLU(),
                                nn.Flatten(),nn.Linear(400,64),nn.ReLU())

    def pool(self,nodes):
        seen=nodes[:,:,0:1]>0
        return (self.shared(nodes)*seen).mean(dim=1)

    def forward(self,batch):
        return torch.cat((batch.own,self.pool(batch.nodes),
                          self.grid(batch.coverage[:,None].float()/100.)),dim=1)
