"""Audit saved replay and trajectories without adding training steps."""
import sys, json, csv, collections, hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.config import get_spec, GRID_SIZE, ACTIONS
from uav92.maps import make_map, TRAIN_SEEDS
from uav92.training_config import TrainConfig
from uav92.agents.dqn import DQN
from uav92.uav_env import UAVEnv
from uav92.baselines import Greedy
from uav92.evaluate import evaluate
from unittest.mock import patch

torch.set_num_threads(1)
OUT=ROOT/'reports/dqn_diagnosis_2000m'
OUT.mkdir(exist_ok=True)
summary=json.loads((ROOT/'work/uav2000_pilot/summary.json').read_text())
seed_lookup={tuple(make_map(seed).flatten()):seed for seed in TRAIN_SEEDS}
results=[]
for row in summary['results']:
    folder=ROOT/row['folder']
    print('LOAD',row['drone'],flush=True)
    data=torch.load(folder/'latest.pt',map_location='cpu',weights_only=True)
    spec=get_spec(row['drone']); cfg=TrainConfig(**{**data['meta']['config'],'seeds':tuple(data['meta']['config']['seeds'])})
    replay=data['state']['replay'];buf=replay['buf'][:replay['size']]
    s=np.asarray([r[0] for r in buf],dtype=np.float64)
    a=np.asarray([r[1] for r in buf],dtype=int)
    reward=np.asarray([r[2] for r in buf])
    ns=np.asarray([r[3] for r in buf],dtype=np.float64)
    term=np.asarray([r[4] for r in buf],dtype=bool)
    trunc=np.asarray([r[5] for r in buf],dtype=bool)
    pos=np.rint(s[:,:2]*(GRID_SIZE-1)).astype(int)
    npos=np.rint(ns[:,:2]*(GRID_SIZE-1)).astype(int)
    mask=s[:,44:64].astype(int);nmask=ns[:,44:64].astype(int)
    targets=np.rint(s[:,4:44].reshape(-1,20,2)*(GRID_SIZE-1)).astype(int)+pos[:,None,:]
    raw=pos+np.asarray(ACTIONS)[a]
    wall=np.any((raw<0)|(raw>=GRID_SIZE),axis=1)
    expected_pos=np.where(wall[:,None],pos,raw)
    hit=(mask==1)&np.all(targets==npos[:,None,:],axis=2)
    expected_mask=mask.copy();expected_mask[hit]=0
    k=mask.sum(axis=1)-nmask.sum(axis=1)
    cost=spec.step_energy_j+k*spec.collection_energy_j
    # Reconstruct the reward independently in integer grid coordinates.
    distance=np.abs(targets-pos[:,None,:]).sum(axis=2).astype(float)
    distance[mask==0]=np.inf
    nearest=targets[np.arange(len(buf)),np.argmin(distance,axis=1)].copy()
    nearest[mask.sum(axis=1)==0]=[0,0]
    shaping=.2*(np.abs(pos-nearest).sum(axis=1)-np.abs(npos-nearest).sum(axis=1))
    before=s[:,2]*spec.task_available_energy_j
    remain=before-cost
    landing=(remain>0)&(nmask.sum(axis=1)==0)&np.all(npos==0,axis=1)
    remain[landing]-=spec.landing_energy_j
    success=landing&(remain>=0)
    expected_term=(remain<=0)|landing
    expected_reward=20*k-.001*cost+shaping-2*wall+150*success-100*(expected_term&~success)
    energy_error=np.abs(np.maximum(0,remain)/spec.task_available_energy_j-ns[:,2])
    random_rng=np.random.default_rng(42)
    random_count=0;random_action_mismatch=0
    for step,action in enumerate(a):
        eps=max(cfg.epsilon_end,cfg.epsilon_start-(cfg.epsilon_start-cfg.epsilon_end)*step/cfg.decay_steps)
        if random_rng.random()<eps:
            random_count+=1
            random_action_mismatch+=int(random_rng.integers(0,4)!=action)
    episode_indices=np.r_[0,np.flatnonzero(term[:-1]|trunc[:-1])+1]
    map_seeds=[seed_lookup[tuple(targets[i].flatten())] for i in episode_indices]
    csv_actions=[];trajectories=[]
    for seed in range(1000,1050):
        with (folder/'trajectories'/f'map_{seed}.csv').open(encoding='utf8') as f:
            trace=list(csv.DictReader(f))
        rows=trace[1:]
        actions=[int(r['action']) for r in rows]
        csv_actions.append(actions)
        points=[(r['x'],r['y']) for r in trace]
        trajectories.append(dict(seed=seed,steps=len(rows),wall_steps=sum(r['hit_wall']=='True' for r in rows),
            unique_positions=len(set(points)),same_as_two_steps_ago=sum(points[i]==points[i-2] for i in range(2,len(points))),
            collected=int(trace[-1]['collected']),action_counts=dict(collections.Counter(actions))))
    agent=DQN(cfg,42,'cuda' if torch.cuda.is_available() else 'cpu')
    agent.online.load_state_dict(data['agent']['online']);agent.target.load_state_dict(data['agent']['target'])
    all_finite=all(torch.isfinite(t).all().item() for t in agent.online.parameters())
    evaluation=[];track_sets=[]
    for batch_size in (1,16):
        tracks=[]
        class TrackingEnv(UAVEnv):
            def reset(self,*args,**kwargs):
                self.actions=[];tracks.append(self.actions)
                return super().reset(*args,**kwargs)
            def step(self,action):
                self.actions.append(int(action));return super().step(action)
        with patch('uav92.evaluate.UAVEnv',TrackingEnv):
            stats=evaluate(agent,[make_map(seed) for seed in range(1000,1050)],row['drone'],0,batch_size=batch_size)
        evaluation.append(stats);track_sets.append(tracks)
    train_stats=evaluate(agent,[make_map(seed) for seed in TRAIN_SEEDS],row['drone'],0)
    result=dict(drone=row['drone'],checkpoint=str(folder/'latest.pt'),step=data['state']['step'],updates=data['state']['updates'],
        finite_weights=all_finite,replay_size=len(buf),positive_reward_steps=int((reward>0).sum()),
        collection_steps=int((k>0).sum()),nodes_collected_during_training=int(k.sum()),
        all_collected_next_states=int((nmask.sum(axis=1)==0).sum()),successful_transitions=int(success.sum()),
        terminated_episodes=int(term.sum()),truncated_episodes=int(trunc.sum()),
        unique_training_maps=len(set(map_seeds)),episode_count=len(episode_indices),
        random_actions=random_count,random_pct=100*random_count/len(buf),epsilon_end_of_pilot=eps,
        random_action_mismatches=random_action_mismatch,rng_state_matches=random_rng.bit_generator.state==data['agent']['rng'],
        action_transition_errors=int(np.any(expected_pos!=npos,axis=1).sum()),
        collection_mask_errors=int(np.any(expected_mask!=nmask,axis=1).sum()),
        terminal_errors=int((expected_term!=term).sum()),reward_max_abs_error=float(np.max(np.abs(expected_reward-reward))),
        normalized_energy_max_abs_error=float(energy_error.max()),
        optimizer_step_counts=sorted({int(st['step']) for st in data['agent']['opt']['state'].values()}),
        weight_fingerprint=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in agent.online.parameters())).hexdigest(),
        trajectories=trajectories,test_reproduced=evaluation[0],test_batch=evaluation[1],train_maps_eval=train_stats,
        scalar_batch_actions_equal=track_sets[0]==track_sets[1],saved_actions_reproduced=track_sets[0]==csv_actions)
    assert result['action_transition_errors']==result['collection_mask_errors']==result['terminal_errors']==0
    assert result['reward_max_abs_error']<1e-7 and energy_error.max()<2e-7
    assert random_action_mismatch==0 and result['rng_state_matches']
    assert result['scalar_batch_actions_equal'] and result['saved_actions_reproduced']
    assert all_finite and result['optimizer_step_counts']==[10000]
    results.append(result)
    (OUT/'diagnostics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('trajectories','test_reproduced','test_batch','train_maps_eval')},ensure_ascii=False),flush=True)
    print('TEST vs TRAIN collection',result['test_reproduced']['collected_nodes'],train_stats['collected_nodes'],flush=True)
    del data,buf,s,ns,agent
