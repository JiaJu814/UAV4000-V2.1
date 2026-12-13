"""Common physical evaluation for learned Q argmax and one-step planning."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.goal_direction import encode_direction


def assess(agent,planning=False,seeds=range(2000,2020),serial=False):
    envs=[UAVEnv('DJI M4E',0) for _ in seeds]
    for env,seed in zip(envs,seeds):env.reset(targets=make_map(seed))
    histories=[[(env.pos,env.mask.copy())] for env in envs]
    records=[dict(map_seed=seed,steps=0,cycle=0,walls=0) for seed in seeds]
    active=list(range(len(envs)))
    while active:
        if planning:
            if serial:actions=[int(agent.plan_batch([envs[i]])[0]) for i in active]
            else:actions=agent.plan_batch([envs[i] for i in active])
        else:
            obs=[encode_direction(UAVEnv.obs(envs[i])) for i in active]
            actions=[agent.act(o) for o in obs] if serial else agent.act_batch(obs)
        remaining=[]
        for i,a in zip(active,actions):
            obs,r,t,u,info=envs[i].step(int(a));history=histories[i];record=records[i]
            record['steps']+=1;record['walls']+=int(info['hit_wall'])
            if len(history)>=2 and envs[i].pos==history[-2][0] and np.array_equal(envs[i].mask,history[-2][1]):record['cycle']+=1
            history.append((envs[i].pos,envs[i].mask.copy()))
            if t or u:
                record.update(collected=info['collected_nodes'],success=bool(info['success']),
                    battery_pct=info['battery_remaining_pct'],positions_grid=[p for p,m in history],
                    unique_positions=len({p for p,m in history}),final_position=envs[i].pos)
            else:remaining.append(i)
        active=remaining
    metrics=dict(collection_pct=5*float(np.mean([r['collected'] for r in records])),
        success_pct=100*float(np.mean([r['success'] for r in records])),battery_pct=float(np.mean([r['battery_pct'] for r in records])),
        two_step_return_pct=100*sum(r['cycle'] for r in records)/sum(r['steps']-1 for r in records),
        wall_pct=100*sum(r['walls'] for r in records)/sum(r['steps'] for r in records),
        unique_positions=float(np.mean([r['unique_positions'] for r in records])))
    return metrics,records
