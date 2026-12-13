"""4000 m 2x2 pilot: only state ordering and exploration strategy vary."""
import os,sys,json,time,hashlib,argparse,itertools,subprocess
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.diagnostic_variants import nearest_first,PersistentDQN
from uav92.agents.dqn import DQN
from uav92.training_config import TrainConfig
from uav92.uav_env import UAVEnv
from uav92.train_q import train_q
from uav92.config import environment_config
from uav92.maps import make_map
from tools.diagnose_dqn_factors import assess,DiagnosticEnv

WORK=ROOT/'work/state_exploration_4000m'
CORE=['config.py','observation.py','reward.py','uav_env.py','energy.py','geometry.py',
      'terminal.py','maps.py','training_config.py','train_q.py','agents/dqn.py',
      'agents/replay.py','agents/networks.py']


class VariantEnv(DiagnosticEnv):
    def __init__(self,seed,sorted_state):
        super().__init__(seed,False,.2)
        self.variant_sorted=sorted_state
        self.agent=None

    def obs(self):
        original=UAVEnv.obs(self)
        return nearest_first(original) if self.variant_sorted else original

    def reset(self,**kwargs):
        if self.agent is not None and hasattr(self.agent,'reset_exploration'):
            self.agent.reset_exploration()
        return super().reset(**kwargs)


def parity_check():
    """Same actions must have exactly the same physical state/reward/termination."""
    rng=np.random.default_rng(123)
    for seed in (2000,2001):
        a=UAVEnv();b=VariantEnv(42,True)
        a.reset(targets=make_map(seed));b.reset(targets=make_map(seed))
        for _ in range(600):
            action=int(rng.integers(4))
            oa,ra,ta,ua,ia=a.step(action);ob,rb,tb,ub,ib=b.step(action)
            assert ra==rb and ta==tb and ua==ub and ia==ib
            assert a.pos==b.pos and a.remaining==b.remaining
            np.testing.assert_array_equal(ob,nearest_first(oa))
            if ta or ua:break


def worker(s,e,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cfg=replace(TrainConfig(),steps=40000)
    cfg.validate()
    folder=WORK/f'S{s}E{e}_seed{seed}';folder.mkdir(exist_ok=False)
    agent=(PersistentDQN if e else DQN)(cfg,seed,'cpu')
    env=VariantEnv(seed,bool(s));env.agent=agent
    curve=[];start=time.perf_counter()
    class Progress:
        loss=None
        def step(self,*args):pass
    progress=Progress()
    def evaluate(state):
        stats=assess(agent,sorted_state=bool(s))
        row=dict(step=state['step'],updates=state['updates'],loss=progress.loss,
                 training=dict(env.counts),**stats)
        if e:row['exploration']=dict(agent.stats)
        curve.append(row)
        (folder/'curve.json').write_text(json.dumps(curve,indent=2))
        print(folder.name,json.dumps(row),flush=True)
    final=train_q(env,agent,cfg,seed,evaluate,progress=progress)
    assert final['step']==40000 and final['updates']==7500
    data=dict(name=folder.name,sorted_state=bool(s),persistent=bool(e),seed=seed,
              config=asdict(cfg),persistence_steps=8 if e else None,
              seconds=time.perf_counter()-start,final=curve[-1],curve=curve)
    # All observations entering replay use the selected encoder; the evaluator
    # uses exactly the same stable nearest-first transformation.
    torch.save(dict(online=agent.online.state_dict(),metadata=data),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(data,indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',nargs=3,type=int)
    args=parser.parse_args()
    if args.worker:worker(*args.worker);return
    assert environment_config()['coordinate_span_m']==4000
    WORK.mkdir(exist_ok=True)
    if (WORK/'protocol.json').exists():raise RuntimeError('Pilot directory already exists; do not overwrite')
    parity_check()
    protocol=dict(environment=environment_config(),drone='DJI M4E',radius_m=0,
                  train_seeds=[42,43],validation_map_seeds=list(range(2000,2020)),
                  config=asdict(replace(TrainConfig(),steps=40000)),total_steps=320000,
                  state=['raw64','nearest_first64'],exploration=['iid_epsilon','persistent_8'],
                  epsilon_decision='Every 8 steps for both random and greedy modes; same epsilon schedule',
                  boundary='Resample a valid random direction; no greedy action masking',
                  workers=4,device='cpu',physical_reward_parity_check=True,
                  core_sha256={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest() for f in CORE})
    (WORK/'protocol.json').write_text(json.dumps(protocol,indent=2))
    running=[];tasks=list(itertools.product((0,1),(0,1),(42,43)))
    process_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
    while tasks or running:
        while tasks and len(running)<4:
            s,e,seed=tasks.pop(0);name=f'S{s}E{e}_seed{seed}'
            log=(WORK/f'{name}.log').open('w',encoding='utf-8')
            p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),
                                '--worker',str(s),str(e),str(seed)],cwd=ROOT,env=process_env,
                               stdout=log,stderr=subprocess.STDOUT)
            running.append((name,p,log));print('START',name,p.pid,flush=True)
        remaining=[]
        for name,p,log in running:
            code=p.poll()
            if code is None:remaining.append((name,p,log))
            else:
                log.close();print('FINISH',name,code,flush=True)
                if code:raise RuntimeError(f'{name} failed')
        running=remaining;time.sleep(1)
    print('STATE_EXPLORATION_PILOT_FINISHED',flush=True)


if __name__=='__main__':main()
