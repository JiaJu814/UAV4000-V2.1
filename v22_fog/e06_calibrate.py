"""E06 zero-update geometry check on open diagnostic maps."""
import copy
import time
import json
import numpy as np
from .fog_env import FogEnv
from .config import FogConfig
from .sense import forecast, sectors, _dirs
from .e06 import BASE
from .monitor import atomic
from .maps import seed_range


def calibrate():
    result=[]
    durations={'DE0':[],'DE':[]}
    for seed in seed_range('diagnostic'):
        env=FogEnv(FogConfig("bilinear"),split="diagnostic")
        env.reset(seed=seed)
        # Include carried polling windows and a range of launch speeds.
        rng=np.random.default_rng(seed)
        u=rng.uniform(.2,1,size=2)
        for _ in range((seed-21000)*3):
            env.step(u)
        count=env.covered_cells
        for key in durations:
            now=time.perf_counter_ns()
            if key=='DE0':
                sectors(env.pos,env.cov40)
            else:
                score=forecast(env.pos,env.vel,env.cov40,env.poll,8)
            durations[key].append((time.perf_counter_ns()-now)/1e6)
        for i,action in enumerate(_dirs):
            branch=copy.deepcopy(env)
            for _ in range(8):
                branch.step(action)
            actual=(branch.covered_cells-count)/160000.
            result.append(dict(seed=seed,heading=i,score=score[i],actual=actual))
    error=np.array([r['score']-r['actual'] for r in result])
    summary=dict(n=len(result),mae_fraction=float(abs(error).mean()),
                 max_fraction=float(abs(error).max()),median_p95_ms={
                     k:np.percentile(x,[50,95]).tolist() for k,x in durations.items()})
    print(summary,flush=True)
    atomic(BASE/'calibration.json',dict(summary=summary,rows=result))


if __name__=='__main__':
    calibrate()
