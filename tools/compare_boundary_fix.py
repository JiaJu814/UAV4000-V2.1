"""4000 m fixed-budget before/after test of consistent boundary masking."""
import os,sys,json,time,hashlib,argparse,itertools,subprocess
from pathlib import Path
from dataclasses import replace,asdict
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.boundary_policy import BoundaryPersistentDQN
from uav92.diagnostic_variants import PersistentDQN
from uav92.goal_direction import DirectionQNet
from uav92.training_config import TrainConfig
from uav92.train_q import train_q
from uav92.config import environment_config
from tools.compare_goal_direction import GoalEnv,EvaluationAdapter,preflight
from tools.compare_state_exploration import CORE
from tools.diagnose_dqn_factors import assess

WORK=ROOT/'work/boundary_fix_4000m'


def make_agent(mask,seed):
    return (BoundaryPersistentDQN if mask else PersistentDQN)(
        replace(TrainConfig(),steps=40000),seed,'cpu',net=DirectionQNet)


def frozen_check():
    rows=[]
    for seed in (42,43):
        old=torch.load(ROOT/f'work/goal_direction_4000m/G1E1_seed{seed}/weights.pt',map_location='cpu',weights_only=False)
        for mask in (0,1):
            agent=make_agent(mask,seed);agent.online.load_state_dict(old['online'])
            metrics=assess(EvaluationAdapter(agent,True))
            if not mask:
                assert all(abs(metrics[k]-old['metadata']['final'][k])<1e-10 for k in metrics)
            rows.append(dict(seed=seed,mask=bool(mask),training='none; original saved weights',**metrics))
            print('FROZEN',json.dumps(rows[-1]),flush=True)
    (WORK/'frozen_comparison.json').write_text(json.dumps(rows,indent=2))


def worker(mask,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    agent=make_agent(mask,seed);cfg=agent.cfg;cfg.validate()
    folder=WORK/f'M{mask}_seed{seed}';folder.mkdir(exist_ok=False)
    env=GoalEnv(seed,True);env.agent=agent;curve=[];start=time.perf_counter()
    class Progress:
        loss=None
        def step(self,*args):pass
    progress=Progress()
    def evaluate(state):
        metrics=assess(EvaluationAdapter(agent,True))
        row=dict(step=state['step'],updates=state['updates'],loss=progress.loss,
                 training=dict(env.counts),exploration=dict(agent.stats),**metrics)
        curve.append(row);(folder/'curve.json').write_text(json.dumps(curve,indent=2))
        print(folder.name,json.dumps(row),flush=True)
    state=train_q(env,agent,cfg,seed,evaluate,progress=progress)
    assert state['step']==40000 and state['updates']==7500
    if mask:assert env.counts['walls']==0 and all(row['wall_pct']==0 for row in curve)
    data=dict(name=folder.name,mask=bool(mask),seed=seed,config=asdict(cfg),
              network='66-256-256-4',seconds=time.perf_counter()-start,final=curve[-1],curve=curve,
              training_start='fresh initialization, not resumed')
    torch.save(dict(online=agent.online.state_dict(),metadata=data),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(data,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=2,type=int);args=p.parse_args()
    if args.worker:worker(*args.worker);return
    assert environment_config()['coordinate_span_m']==4000
    WORK.mkdir(exist_ok=True)
    if (WORK/'protocol.json').exists():raise RuntimeError('Refusing to overwrite prior comparison')
    torch.set_num_threads(1);preflight()
    prior=json.loads((ROOT/'work/goal_direction_4000m/protocol.json').read_text())
    cfg=json.loads(json.dumps(asdict(replace(TrainConfig(),steps=40000))))
    assert cfg==prior['config']
    sources={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest() for f in CORE}
    assert sources==prior['core_sha256']
    protocol=dict(environment=environment_config(),drone='DJI M4E',radius_m=0,
        config=cfg,training_seeds=[42,43],validation_map_seeds=list(range(2000,2020)),
        total_training_steps=160000,workers=4,device='cpu',
        state='nearest first 64 + sign(goal delta), 66 inputs',exploration='persistent 8, original epsilon schedule',
        change='exclude movements leaving map in greedy actions, batched eval and TD next-state max',
        environment_wall_rule='unchanged; attempted illegal actions still incur energy and wall penalties',
        core_sha256=sources,
        variant_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['uav92/boundary_policy.py','uav92/diagnostic_variants.py','uav92/goal_direction.py',
             'tools/compare_boundary_fix.py','tools/compare_goal_direction.py','tools/diagnose_dqn_factors.py']})
    (WORK/'protocol.json').write_text(json.dumps(protocol,indent=2))
    frozen_check()
    tasks=list(itertools.product((0,1),(42,43)));running=[]
    process_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
    for mask,seed in tasks:
        name=f'M{mask}_seed{seed}';log=(WORK/f'{name}.log').open('w',encoding='utf-8')
        process=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(mask),str(seed)],
            cwd=ROOT,env=process_env,stdout=log,stderr=subprocess.STDOUT)
        running.append((name,process,log));print('START',name,process.pid,flush=True)
    while running:
        remaining=[]
        for name,process,log in running:
            code=process.poll()
            if code is None:remaining.append((name,process,log))
            else:
                log.close();print('FINISH',name,code,flush=True)
                if code:raise RuntimeError(f'{name} failed; inspect log')
        running=remaining;time.sleep(1)
    print('BOUNDARY_FIX_COMPARISON_FINISHED',flush=True)


if __name__=='__main__':main()
