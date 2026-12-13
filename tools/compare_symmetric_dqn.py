"""Model-free state/action symmetry pilot, fixed original DQN training budget."""
import os,sys,json,time,argparse,hashlib,itertools,subprocess
from pathlib import Path
from dataclasses import replace,asdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uav92.symmetric_dqn import SymmetricDQN
from uav92.training_config import TrainConfig
from uav92.train_q import train_q
from uav92.config import environment_config
from tools.compare_goal_direction import GoalEnv,preflight
from tools.compare_state_exploration import CORE
from tools.assess_lookahead import assess

WORK=ROOT/'work/symmetric_dqn_4000m'


def worker(canonical,boundary,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cfg=replace(TrainConfig(),steps=40000);cfg.validate()
    agent=SymmetricDQN(cfg,seed,'cpu',canonical=bool(canonical),boundary=bool(boundary))
    env=GoalEnv(seed,True);env.agent=agent
    folder=WORK/f'C{canonical}M{boundary}_seed{seed}';folder.mkdir(exist_ok=False)
    curve=[];start=time.perf_counter()
    class Progress:
        loss=None
        def step(self,*args):pass
    progress=Progress()
    def evaluate(state):
        metrics,_=assess(agent,planning=False)
        row=dict(step=state['step'],updates=state['updates'],loss=progress.loss,
            training=dict(env.counts),exploration=dict(agent.stats),**metrics)
        curve.append(row);(folder/'curve.json').write_text(json.dumps(curve,indent=2))
        print(folder.name,json.dumps(row),flush=True)
    result=train_q(env,agent,cfg,seed,evaluate,progress=progress)
    assert result['step']==40000 and result['updates']==7500 and len(result['replay'])==40000
    if not canonical:
        prior=(ROOT/f'work/boundary_fix_4000m/M1_seed{seed}/weights.pt') if boundary else (
            ROOT/f'work/goal_direction_4000m/G1E1_seed{seed}/weights.pt')
        old=torch.load(prior,map_location='cpu',weights_only=False)
        assert all(torch.equal(value,old['online'][key]) for key,value in agent.online.state_dict().items())
    data=dict(name=folder.name,seed=seed,canonical=bool(canonical),boundary=bool(boundary),
        config=asdict(cfg),network='66-256-256-4',parameters=sum(p.numel() for p in agent.online.parameters()),
        seconds=time.perf_counter()-start,final=curve[-1],curve=curve,
        transition_model_queries=0,td_update='original DQN, no double/dueling/planning',replay='original uniform',
        exploration='original persistent8 WORLD directions, original epsilon schedule')
    torch.save(dict(online=agent.online.state_dict(),metadata=data),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(data,indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',nargs=3,type=int);args=parser.parse_args()
    if args.worker:worker(*args.worker);return
    WORK.mkdir(exist_ok=True)
    if (WORK/'protocol.json').exists():raise RuntimeError('Refusing to overwrite pilot')
    assert environment_config()['coordinate_span_m']==4000;preflight()
    cfg=json.loads(json.dumps(asdict(replace(TrainConfig(),steps=40000))))
    prior=json.loads((ROOT/'work/boundary_fix_4000m/protocol.json').read_text());assert cfg==prior['config']
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest() for f in CORE};assert core==prior['core_sha256']
    protocol=dict(environment=environment_config(),drone='DJI M4E',radius_m=0,config=cfg,
        seeds=[42,43],validation_map_seeds=list(range(2000,2020)),training_steps=320000,
        factors=dict(canonical_frame=[False,True],boundary_constraint=[False,True]),
        method='same DQN; optional invertible x/y frame for state and action labels',
        physical_exploration_unchanged=True,transition_model_queries=0,
        workers=4,device='cpu',core_sha256=core,
        variant_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['uav92/symmetric_dqn.py','uav92/diagnostic_variants.py','uav92/goal_direction.py',
             'tools/compare_symmetric_dqn.py','tools/assess_lookahead.py']})
    (WORK/'protocol.json').write_text(json.dumps(protocol,indent=2))
    tasks=list(itertools.product((0,1),(0,1),(42,43)));running=[]
    process_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
    while tasks or running:
        while tasks and len(running)<4:
            c,m,seed=tasks.pop(0);name=f'C{c}M{m}_seed{seed}'
            log=(WORK/f'{name}.log').open('w',encoding='utf-8')
            p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(c),str(m),str(seed)],
                cwd=ROOT,env=process_env,stdout=log,stderr=subprocess.STDOUT)
            running.append((name,p,log));print('START',name,p.pid,flush=True)
        remaining=[]
        for name,p,log in running:
            code=p.poll()
            if code is None:remaining.append((name,p,log))
            else:
                log.close();print('FINISH',name,code,flush=True)
                if code:raise RuntimeError(f'{name} failed')
        running=remaining;time.sleep(1)
    print('SYMMETRIC_DQN_PILOT_FINISHED',flush=True)


if __name__=='__main__':main()
