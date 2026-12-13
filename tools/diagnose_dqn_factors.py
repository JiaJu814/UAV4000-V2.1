"""Isolated 2x2x2 diagnostic, no modifications to the main experiment."""
import os, sys, json, time, argparse, itertools, subprocess, threading, hashlib
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.config import environment_config,GRID_SIZE
from uav92.uav_env import UAVEnv
from uav92.agents.dqn import DQN
from uav92.train_q import train_q
from uav92.training_config import TrainConfig
from uav92.maps import make_map
from uav92.baselines import Greedy

WORK=ROOT/'work/dqn_factors_4000m'
VALIDATION=tuple(range(2000,2020))

def transform(obs,sorted_state=False,home=False):
    if not sorted_state:return obs
    out=obs.copy();xy=obs[4:44].reshape(20,2);mask=obs[44:64]
    distance=np.abs(np.rint(xy*(GRID_SIZE-1))).sum(axis=1)
    distance[mask==0]=np.inf
    order=np.argsort(distance,kind='stable')
    out[4:44]=xy[order].flatten();out[44:64]=mask[order]
    if home and not mask.any():
        out[4:6]=-obs[:2];out[44]=1
    return out

def assess(agent,sorted_state=False,home=False,policy=None):
    envs=[UAVEnv('DJI M4E',0) for _ in VALIDATION]
    observations=[env.reset(targets=make_map(seed))[0] for env,seed in zip(envs,VALIDATION)]
    histories=[[(env.pos,env.mask.copy())] for env in envs]
    sums=[dict(steps=0,cycle=0,wall=0) for env in envs]
    active=list(range(len(envs)));finished={}
    while active:
        if policy:
            actions=[policy.act(observations[i]) for i in active]
        else:
            actions=agent.act_batch([transform(observations[i],sorted_state,home) for i in active])
        remaining=[]
        for i,a in zip(active,actions):
            observations[i],r,t,u,info=envs[i].step(int(a))
            record=sums[i];record['steps']+=1;record['wall']+=info['hit_wall']
            history=histories[i]
            if len(history)>=2 and envs[i].pos==history[-2][0] and np.array_equal(envs[i].mask,history[-2][1]):
                record['cycle']+=1
            history.append((envs[i].pos,envs[i].mask.copy()))
            if t or u:finished[i]=info
            else:remaining.append(i)
        active=remaining
    return dict(collection_pct=5*float(np.mean([r['collected_nodes'] for r in finished.values()])),
        success_pct=100*float(np.mean([r['success'] for r in finished.values()])),
        battery_pct=float(np.mean([r['battery_remaining_pct'] for r in finished.values()])),
        two_step_return_pct=100*sum(r['cycle'] for r in sums)/sum(max(1,r['steps']-1) for r in sums),
        wall_pct=100*sum(r['wall'] for r in sums)/sum(r['steps'] for r in sums),
        unique_positions=float(np.mean([len({p for p,m in h}) for h in histories])))

class DiagnosticEnv(UAVEnv):
    def __init__(self,seed,sorted_state,strength,home=False):
        super().__init__('DJI M4E',0,seed)
        self.sorted_state=sorted_state;self.strength=strength;self.home=home
        self.counts=dict(collection_events=0,nodes=0,full_states=0,successes=0,episodes=0,walls=0)
    def obs(self):return transform(super().obs(),self.sorted_state,self.home)
    def step(self,action):
        before=int((self.mask==0).sum())
        obs,r,t,u,info=super().step(action)
        # Change only the coefficient of the existing, preselected-target distance term.
        original=info['reward_terms']['shaping']
        r+=(self.strength/.2-1)*original
        k=info['collected_nodes']-before
        self.counts['collection_events']+=int(k>0);self.counts['nodes']+=k
        self.counts['full_states']+=int(not self.mask.any())
        self.counts['successes']+=int(info['success']);self.counts['walls']+=int(info['hit_wall'])
        self.counts['episodes']+=int(t or u)
        return obs,r,t,u,info

def worker(state,reward,explore,seed,steps,home=False,label=None):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    name=label or f'S{state}R{reward}E{explore}_seed{seed}'
    folder=WORK/name;folder.mkdir(exist_ok=True)
    cfg=replace(TrainConfig(),steps=steps,decay_steps=20000 if explore else 200000)
    cfg.validate()
    agent=DQN(cfg,seed,'cpu')
    env=DiagnosticEnv(seed,bool(state),1.0 if reward else .2,home)
    curve=[];start=time.perf_counter()
    def measure(current):
        stats=assess(agent,bool(state),home)
        row=dict(step=current['step'],updates=current['updates'],loss=progress.loss,
                 training=dict(env.counts),**stats)
        curve.append(row)
        (folder/'curve.json').write_text(json.dumps(curve,indent=2))
        print(name,json.dumps(row),flush=True)
    class Progress:
        loss=None
        def step(self,*args):pass
    progress=Progress()
    result=train_q(env,agent,cfg,seed,measure,progress=progress)
    final=dict(name=name,state_sorted=bool(state),reward_strength=env.strength,
        short_exploration=bool(explore),home_explicit=home,seed=seed,
        config=asdict(cfg),seconds=time.perf_counter()-start,environment=environment_config(),
        final=curve[-1],curve=curve)
    torch.save(dict(online=agent.online.state_dict(),config=asdict(cfg),diagnostic=final),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(final,indent=2))
    assert result['step']==steps and result['updates']==(steps-cfg.warmup)//cfg.train_freq

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',nargs=4,type=int)
    p.add_argument('--steps',type=int,default=40000)
    p.add_argument('--home',action='store_true')
    p.add_argument('--label')
    args=p.parse_args()
    assert environment_config()['coordinate_span_m']==4000
    WORK.mkdir(exist_ok=True)
    if args.worker:
        worker(*args.worker,args.steps,args.home,args.label);return
    tasks=[(*bits,seed) for bits in itertools.product((0,1),repeat=3) for seed in (42,43)]
    protocol=dict(environment=environment_config(),steps=args.steps,seeds=[42,43],
        validation_seeds=VALIDATION,training_seeds=list(range(100)),
        state=['raw64','nearest_first64'],reward_strength=[.2,1.0],
        exploration_decay=[200000,20000],device='cpu',threads_per_worker=1,workers=4,
        total_interactions=len(tasks)*args.steps,
        source_sha256={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest()
              for f in ('config.py','observation.py','reward.py','agents/dqn.py','train_q.py','terminal.py')})
    (WORK/'protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(1)
    reference=assess(None,policy=Greedy())
    (WORK/'greedy_validation.json').write_text(json.dumps(reference,indent=2))
    print('GREEDY_VALIDATION',reference,flush=True)
    running=[]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',MPLBACKEND='Agg')
    while tasks or running:
        while tasks and len(running)<4:
            task=tasks.pop(0);name=f'S{task[0]}R{task[1]}E{task[2]}_seed{task[3]}'
            if (WORK/name/'result.json').exists():continue
            log=(WORK/f'{name}.log').open('w',encoding='utf8')
            proc=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),
                '--worker',*map(str,task),'--steps',str(args.steps)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            running.append((name,proc,log));print('START',name,proc.pid,flush=True)
        left=[]
        for name,proc,log in running:
            code=proc.poll()
            if code is None:left.append((name,proc,log));continue
            log.close();print('FINISH',name,'exit',code,flush=True)
            if code:raise RuntimeError(f'{name} failed; inspect its log')
        running=left;time.sleep(1)
    print('DIAGNOSTIC_FACTORIAL_FINISHED',flush=True)

if __name__=='__main__':main()
