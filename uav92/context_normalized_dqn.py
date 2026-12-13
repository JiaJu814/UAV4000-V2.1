"""Original model-free DQN with information-preserving node-block scaling."""
import numpy as np
import torch
from .config import N_TARGETS
from .diagnostic_variants import PersistentDQN
from .goal_direction import DirectionQNet
from .agents.inference import greedy_batch

NODE_SCALE=1.0/np.sqrt(N_TARGETS)


def normalize_nodes(observations):
    states=np.array(observations,dtype=np.float32,copy=True)
    if states.shape[-1]!=66:raise ValueError('expected 66D goal-direction states')
    states[...,4:64]*=NODE_SCALE
    return states


class ContextNormalizedDQN(PersistentDQN):
    def __init__(self,cfg,seed,device='cpu'):
        super().__init__(cfg,seed,device,net=DirectionQNet)

    @torch.no_grad()
    def _greedy_action(self,obs):
        state=torch.as_tensor(normalize_nodes(obs),device=self.device)
        return int(self.online(state).argmax().item())

    @torch.no_grad()
    def act_batch(self,observations):
        if not len(observations):return np.empty(0,dtype=np.int64)
        states=normalize_nodes(observations)
        def direct(obs,explore=False):
            return int(self.online(torch.as_tensor(obs,device=self.device)).argmax().item())
        return greedy_batch(self.online,states,self.device,direct)

    def update(self,batch):
        s,a,r,ns,t,u=batch
        return super().update((normalize_nodes(s),a,r,normalize_nodes(ns),t,u))
