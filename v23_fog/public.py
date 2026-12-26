"""D04 fixed-query boundary. Only Observation is passed to a policy."""
from math import isfinite, log10
from typing import NamedTuple

import numpy as np

from v22_fog.config import FogConfig, WORLD
from v22_fog.fog_env import FogEnv
from v22_fog.polling import in_lens
from .history import RadioHistory, Reply, N
from .feedback import public_reward
from .signal import SIGMAS


class Observation(NamedTuple):
    own: np.ndarray
    radio: np.ndarray
    service: np.ndarray
    coverage: np.ndarray


class _Plant(FogEnv):
    """Simulator internals. No inherited target-ordered feature vector is built."""
    def __init__(self, split, sigma):
        if type(sigma) not in (int,float) or sigma not in SIGMAS:
            raise ValueError("unregistered noise")
        super().__init__(FogConfig("bilinear"), split=split)
        self.sigma=sigma

    def _frame(self,nodes):
        return None

    def reset(self,*,seed):
        super().reset(seed=seed)
        self.radio=RadioHistory()
        self.ack=np.zeros(N)
        self.noise=np.random.default_rng([self.map_seed,2302])

    def _receive(self,times,path):
        before=self.left_s.copy()
        used=super()._receive(times,path)
        delivered=before-self.left_s
        if np.any(delivered<0) or abs(delivered.sum()-used)>1e-7:
            raise ValueError("invalid ACK")
        self.ack+=delivered
        return used

    def _answer(self,window):
        end=window.q_end
        ids=np.flatnonzero(in_lens(self._targets,window.q_start,end,self.config.radius_m))
        result=super()._answer(window)
        packets=[]
        for i in ids:
            level=-40.-20.*log10(max(1.,float(np.linalg.norm(self._targets[i]-end))))
            packets.append(Reply(int(i),level+self.sigma*float(self.noise.standard_normal()),
                                 float(self._required_s[i])))
        self.radio.complete(self.steps*WORLD.dt_s+window.end_s,tuple(map(float,end)),packets)
        return result


def observe(plant):
    poll=plant.poll
    enabled=isfinite(poll.next_trigger_m)
    delta=poll.next_trigger_m-poll.distance_m if enabled else 0.
    start=np.zeros(2) if poll.q_start is None else poll.q_start
    now=plant.steps*WORLD.dt_s
    radio,demand=plant.radio.observe(now)
    own=np.array([*plant.pos,*plant.vel,plant.remaining,now,enabled,delta,
                  poll.query_rem_s,*start],dtype=np.float32)
    return Observation(own,radio,np.column_stack((demand,plant.ack)).astype(np.float32),
                       plant.cov40.copy())


class PublicEnv:
    """The reset seed belongs to the driver, never to the agent."""
    def __init__(self, *, split="diagnostic", sigma=0):
        self._plant=_Plant(split,sigma)

    def reset(self, *, seed):
        self._plant.reset(seed=seed)
        return observe(self._plant)

    def step(self, action):
        e=self._plant
        cap,found=e.ep_cov_r,e.ep_nf_r
        _,_,term,trunc,internal=e.step(action)
        events={k:internal[k] for k in ("k_done","step_energy_j","hit_wall","terminal",
                    "dt_rx_s","query_completed","new_cells","new_found")}
        reward=public_reward(**events,ep_cov_r=cap,ep_nf_r=found)["r_train"]
        return observe(e),float(reward),bool(term),bool(trunc)
