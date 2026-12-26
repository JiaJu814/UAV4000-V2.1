"""Simulator-side D04 instrumentation. Never pass the underlying FogEnv frame to D04."""
from math import log10
import numpy as np
from v22_fog.config import WORLD
from v22_fog.fog_env import FogEnv
from v22_fog.polling import in_lens
from .history import RadioHistory,Reply

SIGMAS=(0,2,5)


class SignalProbe(FogEnv):
    def __init__(self,cfg):
        super().__init__(cfg,split="diagnostic")

    def reset(self,*,seed):
        self.radio={sigma: RadioHistory() for sigma in SIGMAS}
        self.noise=np.random.default_rng([seed,2302])
        self.events=[]
        return super().reset(seed=seed)

    def _answer(self,window):
        end=window.q_end
        ids=np.flatnonzero(in_lens(self._targets,window.q_start,end,self.config.radius_m))
        time=self.steps*WORLD.dt_s+window.end_s
        remaining=self.left_s.copy()
        old=self.discovered.copy()
        cells,new=super()._answer(window)
        if not np.array_equal(self.left_s[old],remaining[old]):
            raise ValueError("duplicate response changed demand")
        packets={s:[] for s in SIGMAS}
        for i in ids:
            level=-40.-20.*log10(max(1.,float(np.linalg.norm(self._targets[i]-end))))
            z=float(self.noise.standard_normal())
            for s in SIGMAS:
                packets[s].append(Reply(int(i),level+s*z,float(self._required_s[i])))
        for s in SIGMAS:
            self.radio[s].complete(time,tuple(map(float,end)),packets[s])
        self.events.append((time,packets))
        return cells,new
