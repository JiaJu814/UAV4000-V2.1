"""Read-only replay of the seed43 boundary failures."""
import sys,json,copy
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.goal_direction import DirectionQNet,encode_direction
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.reward import nearest


def main():
    torch.set_num_threads(1)
    out=ROOT/'work/boundary_fix_4000m';out.mkdir(exist_ok=True)
    saved=torch.load(ROOT/'work/goal_direction_4000m/G1E1_seed43/weights.pt',map_location='cpu',weights_only=False)
    net=DirectionQNet();net.load_state_dict(saved['online']);net.eval()
    episodes=[]
    for seed in (2011,2013,2019):
        env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(seed));walls=[];records=[]
        while True:
            encoded=encode_direction(obs)
            with torch.no_grad():q=net(torch.tensor(encoded,dtype=torch.float32)).numpy()
            a=int(q.argmax());old=env.pos;target=tuple(map(int,nearest(old,env.targets,env.mask)))
            alternatives=[]
            if a==0 and old[0]==80 and not walls:
                for candidate in range(4):
                    trial=copy.deepcopy(env);no,r,t,u,info=trial.step(candidate)
                    alternatives.append(dict(action=candidate,position=trial.pos,
                        reward=r,hit_wall=bool(info['hit_wall']),reward_terms=info['reward_terms']))
            obs,r,t,u,info=env.step(a)
            if info['hit_wall']:
                row=dict(step=env.steps,position_grid=old,target_grid=target,
                    direction=encoded[64:].tolist(),q_east_south_west_north=q.tolist(),
                    action=a,reward=r,battery_pct=info['battery_remaining_pct'])
                if alternatives:row['one_step_alternatives']=alternatives
                walls.append(row)
            records.append(dict(step=env.steps,position_grid=old,action=a,hit_wall=bool(info['hit_wall'])))
            if t or u:break
        result=dict(map_seed=seed,wall_count=len(walls),first_wall=walls[0],last_wall=walls[-1],
                    collected=info['collected_nodes'],success=bool(info['success']),wall_steps=walls,steps=records)
        episodes.append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('wall_steps','steps')},ensure_ascii=False),flush=True)
    (out/'boundary_diagnosis.json').write_text(json.dumps(dict(training=saved['metadata']['final']['training'],episodes=episodes),indent=2))


if __name__=='__main__':main()
