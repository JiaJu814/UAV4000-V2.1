"""Re-evaluate saved pilot checkpoints serially, using no training code path."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.goal_direction import DirectionQNet,encode_direction
from uav92.uav_env import UAVEnv
from uav92.maps import make_map


def main():
    torch.set_num_threads(1)
    work=ROOT/'work/goal_direction_4000m';dest=ROOT/'reports/goal_direction_4000m'
    episodes=[];checks={}
    for path in sorted(work.glob('*/weights.pt')):
        saved=torch.load(path,map_location='cpu',weights_only=False)
        metadata=saved['metadata'];net=DirectionQNet();net.load_state_dict(saved['online']);net.eval()
        current=[]
        for seed in range(2000,2020):
            env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(seed))
            history=[(env.pos,env.mask.copy())];cycle=walls=0;actions=[]
            while True:
                encoded=encode_direction(obs,metadata['direction_enabled'])
                with torch.no_grad():a=int(net(torch.tensor(encoded,dtype=torch.float32)).argmax())
                obs,r,t,u,info=env.step(a);actions.append(a);walls+=int(info['hit_wall'])
                if len(history)>=2 and env.pos==history[-2][0] and np.array_equal(env.mask,history[-2][1]):cycle+=1
                history.append((env.pos,env.mask.copy()))
                if t or u:break
            row=dict(run=metadata['name'],map_seed=seed,steps=env.steps,
                     collected=info['collected_nodes'],success=bool(info['success']),
                     battery_pct=info['battery_remaining_pct'],cycle=cycle,walls=walls,
                     unique_positions=len({p for p,m in history}),
                     final_position=env.pos,landing_j=info['landing_energy_J'],
                     action_sha256=hashlib.sha256(bytes(actions)).hexdigest())
            current.append(row);episodes.append(row)
        measured=dict(collection_pct=5*np.mean([r['collected'] for r in current]),
                      success_pct=100*np.mean([r['success'] for r in current]),
                      battery_pct=np.mean([r['battery_pct'] for r in current]),
                      two_step_return_pct=100*sum(r['cycle'] for r in current)/sum(r['steps']-1 for r in current),
                      wall_pct=100*sum(r['walls'] for r in current)/sum(r['steps'] for r in current),
                      unique_positions=np.mean([r['unique_positions'] for r in current]))
        checks[metadata['name']]={k:abs(float(v)-metadata['final'][k])<1e-10 for k,v in measured.items()}
        assert all(checks[metadata['name']].values()),checks[metadata['name']]
        print(metadata['name'],'SERIAL_MATCH',flush=True)
    (dest/'per_map_serial.json').write_text(json.dumps(episodes,indent=2))
    (dest/'serial_verification.json').write_text(json.dumps(dict(episodes=len(episodes),checks=checks,all_match=True),indent=2))


if __name__=='__main__':main()
