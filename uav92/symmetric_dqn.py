"""Model-free DQN with an optional x/y-symmetry coordinate encoding.

Online/target networks, TD loss, optimizer, replay and epsilon scheduling are
unchanged. Replay records and persistent exploration remain in WORLD axes.
Only network inputs and action labels are converted to/from a canonical frame.
No physical transition/reward model or goal-directed action filter is used.
"""
import numpy as np
import torch
from .diagnostic_variants import PersistentDQN
from .goal_direction import DirectionQNet
from .boundary_policy import constrain
from .agents.inference import greedy_batch

ACTION_SWAP=np.array([3,2,1,0],dtype=np.int64)
FEATURE_SWAP=np.arange(66)
FEATURE_SWAP[:2]=[1,0]
FEATURE_SWAP[4:44]=np.arange(4,44).reshape(20,2)[:,::-1].ravel()
FEATURE_SWAP[64:66]=[65,64]
KEY=np.r_[64:66,0:2,4:44]
SIGN=np.ones(len(KEY),dtype=np.float32);SIGN[2:4]=-1


def canonicalize(observations,enabled=True):
    states=np.asarray(observations,dtype=np.float32)
    scalar=states.ndim==1
    if scalar:states=states[None,:]
    if states.ndim!=2 or states.shape[1]!=66:raise ValueError('expected 66D observations')
    out=states.copy();swap=np.zeros(len(states),dtype=bool)
    if enabled and len(states):
        transposed=states[:,FEATURE_SWAP]
        original_key=states[:,KEY]*SIGN;transposed_key=transposed[:,KEY]*SIGN
        different=original_key!=transposed_key
        first=different.argmax(axis=1);rows=np.arange(len(states))
        swap=different.any(axis=1)&(transposed_key[rows,first]>original_key[rows,first])
        out[swap]=transposed[swap]
    return (out[0],bool(swap[0])) if scalar else (out,swap)


class SymmetricDQN(PersistentDQN):
    def __init__(self,cfg,seed,device='cpu',canonical=False,boundary=False):
        super().__init__(cfg,seed,device,net=DirectionQNet)
        self.canonical=canonical;self.boundary=boundary

    @torch.no_grad()
    def _network_action(self,canonical_obs,explore=False):
        state=torch.as_tensor(canonical_obs,dtype=torch.float32,device=self.device)
        scores=self.online(state)
        if self.boundary:scores=constrain(scores,state)
        return int(scores.argmax().item())

    def _greedy_action(self,world_obs):
        canonical_obs,swap=canonicalize(world_obs,self.canonical)
        action=self._network_action(canonical_obs)
        return int(ACTION_SWAP[action]) if swap else action

    @torch.no_grad()
    def act_batch(self,observations):
        if not len(observations):return np.empty(0,dtype=np.int64)
        states,swap=canonicalize(observations,self.canonical)
        if not self.boundary:
            actions=greedy_batch(self.online,states,self.device,self._network_action)
        else:
            tensor=torch.as_tensor(states,device=self.device)
            scores=constrain(self.online(tensor),tensor).cpu().numpy()
            actions=scores.argmax(axis=1)
            top=np.partition(scores,-2,axis=1)[:,-2:]
            magnitude=np.max(np.where(np.isfinite(scores),np.abs(scores),0),axis=1)
            near=(top[:,1]-top[:,0])<=1e-5*(1+magnitude)
            for i in np.flatnonzero(near):actions[i]=self._network_action(states[i])
        return np.where(swap,ACTION_SWAP[actions],actions)

    def update(self,batch):
        s,a,r,ns,t,u=batch
        canonical_s,swap=canonicalize(s,self.canonical)
        canonical_ns,_=canonicalize(ns,self.canonical)
        canonical_a=np.where(swap,ACTION_SWAP[a],a)
        return super().update((canonical_s,canonical_a,r,canonical_ns,t,u))

    def next_value(self,canonical_ns):
        values=self.target(canonical_ns)
        if self.boundary:values=constrain(values,canonical_ns)
        return values.amax(dim=1)
