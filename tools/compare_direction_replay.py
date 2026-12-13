"""Fixed-budget uniform vs direction-balanced replay, 4000 m pilot only."""
import os,sys,json,time,hashlib,argparse,itertools,subprocess
from pathlib import Path
from dataclasses import asdict
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.compare_boundary_fix import make_agent
from tools.compare_goal_direction import GoalEnv,EvaluationAdapter,preflight
from tools.compare_state_exploration import CORE
from tools.diagnose_dqn_factors import assess
from uav92.agents.replay import Replay
from uav92.direction_replay import DirectionBalancedReplay
from uav92.train_q import train_q
from uav92.config import environment_config

WORK=ROOT/'work/legal_cycle_4000m'


def worker(balanced,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    agent=make_agent(True,seed);cfg=agent.cfg;cfg.validate()
    folder=WORK/f'B{balanced}_seed{seed}';folder.mkdir(exist_ok=False)
    env=GoalEnv(seed,True);env.agent=agent
    replay=(DirectionBalancedReplay if balanced else Replay)(cfg.buffer_size,seed)
    initial=dict(obs=env.reset()[0],step=0,updates=0,replay=replay)
    curve=[];start=time.perf_counter()
    class Progress:
        loss=None
        def step(self,*args):pass
    progress=Progress()
    def evaluate(state):
        metrics=assess(EvaluationAdapter(agent,True))
        row=dict(step=state['step'],updates=state['updates'],loss=progress.loss,
                 training=dict(env.counts),exploration=dict(agent.stats),**metrics)
        if balanced:row['replay_groups']=replay.stats()
        curve.append(row);(folder/'curve.json').write_text(json.dumps(curve,indent=2))
        print(folder.name,json.dumps(row),flush=True)
    state=train_q(env,agent,cfg,seed,evaluate,state=initial,progress=progress)
    assert state['step']==40000 and state['updates']==7500 and len(replay)==40000
    assert env.counts['walls']==0 and all(d['wall_pct']==0 for d in curve)
    if balanced:assert sum(x['sampled_count'] for x in replay.stats())==7500*256
    else:
        previous=torch.load(ROOT/f'work/boundary_fix_4000m/M1_seed{seed}/weights.pt',map_location='cpu',weights_only=False)
        assert all(torch.equal(v,previous['online'][k]) for k,v in agent.online.state_dict().items())
    data=dict(name=folder.name,balanced=bool(balanced),seed=seed,config=asdict(cfg),
              network='66-256-256-4',seconds=time.perf_counter()-start,final=curve[-1],curve=curve,
              total_sampled_td_pairs=7500*256,training_start='fresh initialization, not resumed')
    torch.save(dict(online=agent.online.state_dict(),metadata=data),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(data,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=2,type=int);args=p.parse_args()
    if args.worker:worker(*args.worker);return
    WORK.mkdir(exist_ok=True)
    if (WORK/'protocol.json').exists():raise RuntimeError('Refusing to overwrite this comparison')
    assert environment_config()['coordinate_span_m']==4000
    torch.set_num_threads(1);preflight()
    prior=json.loads((ROOT/'work/boundary_fix_4000m/protocol.json').read_text())
    cfg=json.loads(json.dumps(asdict(make_agent(True,42).cfg)));assert cfg==prior['config']
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest() for f in CORE}
    assert core==prior['core_sha256']
    protocol=dict(environment=environment_config(),drone='DJI M4E',radius_m=0,config=cfg,
        train_seeds=[42,43],validation_map_seeds=list(range(2000,2020)),
        total_comparison_training_steps=160000,extra_diagnostic_reproduction_steps=40000,
        workers=4,device='cpu',
        changes=['only replay sampling: uniform records vs balanced current-goal direction groups'],
        fixed='66D direction state, boundary-masked persistent8 DQN, original reward and all training hyperparameters',
        sampled_td_pairs_per_run=7500*256,validation_transitions_in_replay=False,
        core_sha256=core,variant_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['uav92/direction_replay.py','uav92/boundary_policy.py','uav92/diagnostic_variants.py',
             'uav92/goal_direction.py','tools/compare_direction_replay.py']})
    (WORK/'protocol.json').write_text(json.dumps(protocol,indent=2))
    process_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1');running=[]
    for b,seed in itertools.product((0,1),(42,43)):
        name=f'B{b}_seed{seed}';log=(WORK/f'{name}.log').open('w',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(b),str(seed)],
            cwd=ROOT,env=process_env,stdout=log,stderr=subprocess.STDOUT)
        running.append((name,proc,log));print('START',name,proc.pid,flush=True)
    while running:
        remaining=[]
        for name,proc,log in running:
            code=proc.poll()
            if code is None:remaining.append((name,proc,log))
            else:
                log.close();print('FINISH',name,code,flush=True)
                if code:raise RuntimeError(f'{name} failed')
        running=remaining;time.sleep(1)
    print('DIRECTION_REPLAY_COMPARISON_FINISHED',flush=True)


if __name__=='__main__':main()
