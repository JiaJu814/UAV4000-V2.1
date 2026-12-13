"""Inspect the archived completed 500k DQN run without restoring an environment."""
import zipfile,io,json,csv,re,statistics
from pathlib import Path
import numpy as np
import torch
z=zipfile.ZipFile('D:/Desktop/UAV_training_results_20261213_202007.zip')
root='results/outputs/uav92/DJI M4E_0_DQN_42_f6037687ee57'
meta=json.loads(z.read(root+'/config.json'))
evaluation=json.loads(z.read(root+'/eval_latest.json'))
log=z.read(root+'/progress.log').decode('utf8')
data=torch.load(io.BytesIO(z.read(root+'/latest.pt')),map_location='cpu',weights_only=True)
replay=data['state']['replay'];buf=[r for r in replay['buf'] if r is not None]
all_collected=sum(sum(r[3][44:64])==0 for r in buf)
collection=sum(int(sum(r[0][44:64])-sum(r[3][44:64])) for r in buf)
trajectories=[]
for seed in range(1000,1050):
    rows=list(csv.DictReader(io.StringIO(z.read(root+f'/trajectories/map_{seed}.csv').decode('utf8'))))
    pos=[(r['x'],r['y']) for r in rows]
    trajectories.append(dict(seed=seed,steps=len(rows)-1,collected=int(rows[-1]['collected']),
        final_grid=pos[-1],returned_to_base=pos[-1]==('0','0'),
        unique_positions=len(set(pos)),two_step_repeats=sum(pos[i]==pos[i-2] for i in range(2,len(pos))),
        task_remaining_J=float(rows[-1]['task_remaining_J']),battery_pct=float(rows[-1]['battery_pct'])))
result=dict(run=root,meta=meta,step=data['state']['step'],updates=data['state']['updates'],
    evaluation=evaluation,replay_size=replay['size'],replay_capacity=replay['capacity'],replay_pos=replay['pos'],
    last_buffer_collected_nodes=collection,last_buffer_all_collected_next_states=all_collected,
    logged_successful_training_episodes=len(re.findall(r'本次回合 \d+ 成功',log)),
    test_episodes_ending_at_base=sum(r['returned_to_base'] for r in trajectories),
    test_unique_positions_mean=statistics.mean(r['unique_positions'] for r in trajectories),
    test_two_step_repeat_pct=100*sum(r['two_step_repeats'] for r in trajectories)/sum(r['steps']-1 for r in trajectories),
    trajectories=trajectories)
out=Path('reports/dqn_diagnosis_2000m/old_500k_termination.json')
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k not in ('meta','trajectories')},ensure_ascii=False),flush=True)
