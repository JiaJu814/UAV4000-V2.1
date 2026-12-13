"""Supervised representation and reward probes, separate from DQN experiments."""
import sys,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.diagnose_dqn_factors import transform,WORK
from uav92.agents.networks import QNet
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.baselines import Greedy
torch.set_num_threads(1)

def dataset(seeds):
    states=[];labels=[];is_return=[]
    for seed in seeds:
        env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(seed));step=0
        while True:
            action=Greedy().act(obs)
            if step%8==0:
                states.append(obs);labels.append(action);is_return.append(not env.mask.any())
            obs,r,t,u,_=env.step(action);step+=1
            if t or u:break
    return np.asarray(states),np.asarray(labels),np.asarray(is_return)

train,y,_=dataset(range(80));valid,vy,returning=dataset(range(2000,2020))
checks=[]
for obs,label in zip(np.concatenate((train,valid)),np.r_[y,vy]):
    checks.append(Greedy().act(transform(obs,True))==label)
assert all(checks),'Sorting unexpectedly changed the nearest-target rule'
results=[]
for seed in (42,43):
    for sorted_state in (False,True):
        torch.manual_seed(seed);net=QNet()
        x=torch.from_numpy(np.asarray([transform(s,sorted_state) for s in train],dtype=np.float32))
        vx=torch.from_numpy(np.asarray([transform(s,sorted_state) for s in valid],dtype=np.float32))
        target=torch.from_numpy(y);vtarget=torch.from_numpy(vy)
        opt=torch.optim.Adam(net.parameters(),lr=.001);rng=np.random.default_rng(2025)
        for update in range(1000):
            idx=rng.integers(len(x),size=256)
            loss=nn.functional.cross_entropy(net(x[idx]),target[idx])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            pred=net(vx).argmax(1);correct=(pred==vtarget).numpy()
            training=float((net(x).argmax(1)==target).float().mean())
        row=dict(seed=seed,sorted_state=sorted_state,training_accuracy=training,
            validation_accuracy=float(correct.mean()),
            active_target_accuracy=float(correct[~returning].mean()),
            returning_accuracy=float(correct[returning].mean()) if returning.any() else None)
        results.append(row);print('STATE_PROBE',row,flush=True)

discounted=[]
for seed in range(2000,2020):
    env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(seed));value=0.;discount=1.;steps=0
    while True:
        obs,r,t,u,info=env.step(Greedy().act(obs));value+=discount*r;discount*=.99;steps+=1
        if t or u:break
    discounted.append(dict(seed=seed,value=value,steps=steps,success=info['success']))
cycles=[]
for seed in range(2000,2020):
    env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(seed));a=Greedy().act(obs)
    _,r1,_,_,i1=env.step(a);_,r2,_,_,i2=env.step((a+2)%4)
    if i2['collected_nodes']==0:
        cycles.append(dict(seed=seed,reward1=r1,reward2=r2,cycle_reward=r1+r2))
assert cycles and all(c['cycle_reward']<0 for c in cycles)
out=dict(train_states=len(train),validation_states=len(valid),train_map_seeds=list(range(80)),
    validation_map_seeds=list(range(2000,2020)),updates=1000,probe_lr=.001,
    majority_class_accuracy=float(np.bincount(vy).max()/len(vy)),
    nearest_rule_preserved=all(checks),state_probe=results,
    greedy_discounted_returns=discounted,no_collection_two_move_cycles=cycles,
    scope='Temporary supervised models, not DQN training or reported UAV policy performance')
(WORK/'state_reward_probe.json').write_text(json.dumps(out,indent=2))
print('PROBE_FINISHED',flush=True)
