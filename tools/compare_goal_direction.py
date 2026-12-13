"""Matched 66-input pilots isolating current-target direction features."""
import os,sys,json,time,argparse,hashlib,itertools,subprocess
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.goal_direction import encode_direction,DirectionQNet
from uav92.diagnostic_variants import PersistentDQN
from uav92.agents.dqn import DQN
from uav92.training_config import TrainConfig
from uav92.train_q import train_q
from uav92.uav_env import UAVEnv
from uav92.config import environment_config
from uav92.maps import make_map
from tools.compare_state_exploration import VariantEnv,CORE
from tools.diagnose_dqn_factors import assess

WORK=ROOT/'work/goal_direction_4000m'


class GoalEnv(VariantEnv):
    def __init__(self,seed,enabled):
        super().__init__(seed,True)
        self.direction_enabled=enabled

    def obs(self):
        return encode_direction(UAVEnv.obs(self),self.direction_enabled)


class EvaluationAdapter:
    def __init__(self,agent,enabled):
        self.agent=agent;self.enabled=enabled
    def act_batch(self,observations):
        return self.agent.act_batch([encode_direction(o,self.enabled) for o in observations])


def preflight():
    rng=np.random.default_rng(123)
    for enabled in (False,True):
        raw=UAVEnv();new=GoalEnv(42,enabled)
        raw.reset(targets=make_map(2000));new.reset(targets=make_map(2000))
        while True:
            a=int(rng.integers(4))
            obs,r,t,u,info=raw.step(a);encoded,nr,nt,nu,ni=new.step(a)
            assert (r,t,u,info)==(nr,nt,nu,ni)
            np.testing.assert_array_equal(encoded,encode_direction(obs,enabled))
            if t or u:break


def worker(goal,persistent,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cfg=replace(TrainConfig(),steps=40000);cfg.validate()
    folder=WORK/f'G{goal}E{persistent}_seed{seed}';folder.mkdir(exist_ok=False)
    agent=(PersistentDQN if persistent else DQN)(cfg,seed,'cpu',net=DirectionQNet)
    env=GoalEnv(seed,bool(goal));env.agent=agent
    curve=[];start=time.perf_counter()
    class Progress:
        loss=None
        def step(self,*args):pass
    progress=Progress()
    def evaluate(state):
        metrics=assess(EvaluationAdapter(agent,bool(goal)))
        row=dict(step=state['step'],updates=state['updates'],loss=progress.loss,
                 training=dict(env.counts),**metrics)
        if persistent:row['exploration']=dict(agent.stats)
        curve.append(row);(folder/'curve.json').write_text(json.dumps(curve,indent=2))
        print(folder.name,json.dumps(row),flush=True)
    result=train_q(env,agent,cfg,seed,evaluate,progress=progress)
    assert result['step']==40000 and result['updates']==7500
    # Verify the replay contains the selected feature encoding, not a mix of
    # pre-reset/post-reset states. Same first64 implies identical goal features.
    sample=result['replay'].sample(256)
    for batch in (sample[0],sample[3]):
        for state in batch:
            expected=encode_direction(state[:64],bool(goal))
            # Stable sorting is idempotent; nearest direction unchanged.
            np.testing.assert_array_equal(state,expected)
    data=dict(name=folder.name,direction_enabled=bool(goal),persistent=bool(persistent),seed=seed,
              config=asdict(cfg),network='66-256-256-4',parameters=sum(p.numel() for p in agent.online.parameters()),
              seconds=time.perf_counter()-start,replay_encoding_checked=True,
              final=curve[-1],curve=curve)
    torch.save(dict(online=agent.online.state_dict(),metadata=data),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(data,indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',nargs=3,type=int)
    args=parser.parse_args()
    if args.worker:worker(*args.worker);return
    assert environment_config()['coordinate_span_m']==4000
    WORK.mkdir(exist_ok=True)
    if (WORK/'protocol.json').exists():raise RuntimeError('Refusing to overwrite this pilot')
    preflight()
    cfg=asdict(replace(TrainConfig(),steps=40000))
    previous=json.loads((ROOT/'work/state_exploration_4000m/protocol.json').read_text())
    assert json.loads(json.dumps(cfg))==previous['config']
    original={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest() for f in CORE}
    assert original==previous['core_sha256']
    protocol=dict(environment=environment_config(),drone='DJI M4E',radius_m=0,
                  train_seeds=[42,43],validation_map_seeds=list(range(2000,2020)),
                  config=cfg,total_steps=320000,workers=4,device='cpu',
                  features=['nearest_first64 + two zero pads','nearest_first64 + sign(goal delta)'],
                  network='66-256-256-4 for both controls and candidates',
                  parameter_increase_vs_64=512,exploration=['iid_epsilon','persistent_8'],
                  unchanged_config_verified=True,physical_reward_parity_check=True,
                  core_sha256=original,
                  variant_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
                      ['uav92/goal_direction.py','uav92/diagnostic_variants.py',
                       'tools/compare_goal_direction.py','tools/compare_state_exploration.py',
                       'tools/diagnose_dqn_factors.py']})
    (WORK/'protocol.json').write_text(json.dumps(protocol,indent=2))
    tasks=list(itertools.product((0,1),(0,1),(42,43)));running=[]
    process_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
    while tasks or running:
        while tasks and len(running)<4:
            g,e,seed=tasks.pop(0);name=f'G{g}E{e}_seed{seed}'
            log=(WORK/f'{name}.log').open('w',encoding='utf-8')
            p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',
                                str(g),str(e),str(seed)],cwd=ROOT,env=process_env,
                               stdout=log,stderr=subprocess.STDOUT)
            running.append((name,p,log));print('START',name,p.pid,flush=True)
        remaining=[]
        for name,p,log in running:
            code=p.poll()
            if code is None:remaining.append((name,p,log))
            else:
                log.close();print('FINISH',name,code,flush=True)
                if code:raise RuntimeError(f'{name} failed; check its log')
        running=remaining;time.sleep(1)
    print('GOAL_DIRECTION_PILOT_FINISHED',flush=True)


if __name__=='__main__':main()
