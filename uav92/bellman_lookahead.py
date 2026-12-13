"""Opt-in model-assisted action selection, not a vanilla DQN bug fix.

Only actual training transitions enter replay. Counterfactual steps are queries
to the known deterministic physical model; their additional compute is recorded
separately and does not consume the simulated UAV battery.
"""
import numpy as np
import torch
from .uav_env import UAVEnv
from .goal_direction import encode_direction
from .boundary_policy import BoundaryPersistentDQN,legal_mask,constrain


def physical_copy(env):
    """Copy physical fields only, without agent, counters or RNG side effects."""
    out=UAVEnv.__new__(UAVEnv)
    for key in ('spec','radius','pos','steps','remaining','done','landing'):
        setattr(out,key,getattr(env,key))
    out.targets=env.targets.copy();out.mask=env.mask.copy()
    return out


class BellmanLookaheadDQN(BoundaryPersistentDQN):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.planning_env=None
        self.model_queries=0

    @torch.no_grad()
    def scores_for_envs(self,envs):
        scores=np.full((len(envs),4),-np.inf,dtype=np.float64)
        if not envs:return scores
        current=torch.as_tensor(np.stack([encode_direction(UAVEnv.obs(e)) for e in envs]),device=self.device)
        masks=legal_mask(current).cpu().numpy()
        next_states=[];rewards=[];terms=[];owners=[]
        for i,env in enumerate(envs):
            if env.done:raise RuntimeError('Cannot plan from terminated episode')
            for action in np.flatnonzero(masks[i]):
                trial=physical_copy(env)
                obs,r,t,u,info=trial.step(int(action))
                next_states.append(encode_direction(obs));rewards.append(r);terms.append(t);owners.append((i,action))
        ns=torch.as_tensor(np.stack(next_states),dtype=torch.float32,device=self.device)
        values=constrain(self.online(ns),ns).amax(dim=1).cpu().numpy()
        for (i,a),r,t,v in zip(owners,rewards,terms,values):
            scores[i,a]=r+self.cfg.gamma*(not t)*float(v)
        self.model_queries+=len(owners)
        return scores

    def plan_batch(self,envs):
        scores=self.scores_for_envs(envs)
        if not envs:return np.empty(0,dtype=np.int64)
        actions=scores.argmax(axis=1)
        top=np.partition(scores,-2,axis=1)[:,-2:]
        magnitude=np.max(np.where(np.isfinite(scores),np.abs(scores),0),axis=1)
        near=(top[:,1]-top[:,0])<=1e-5*(1+magnitude)
        if len(envs)>1:
            for i in np.flatnonzero(near):actions[i]=int(self.scores_for_envs([envs[i]])[0].argmax())
        return actions

    def _greedy_action(self,obs):
        if self.planning_env is None:raise RuntimeError('Bind the current physical environment for planning')
        expected=encode_direction(UAVEnv.obs(self.planning_env))
        if not np.array_equal(np.asarray(obs),expected):raise ValueError('Planning environment does not match observation')
        return int(self.plan_batch([self.planning_env])[0])

    def act_batch(self,observations):
        raise RuntimeError('Model-assisted evaluation requires plan_batch(envs), not observations only')
