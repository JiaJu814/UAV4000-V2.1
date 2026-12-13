"""Two 40k-step model-assisted pilots against already reproduced controls."""
import os,sys,json,time,hashlib,argparse,subprocess
from pathlib import Path
from dataclasses import replace,asdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uav92.bellman_lookahead import BellmanLookaheadDQN
from uav92.goal_direction import DirectionQNet
from uav92.training_config import TrainConfig
from uav92.train_q import train_q
from tools.compare_goal_direction import GoalEnv,preflight
from tools.compare_state_exploration import CORE
from tools.assess_lookahead import assess

WORK=ROOT/'work/legal_cycle_4000m'


def worker(seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cfg=replace(TrainConfig(),steps=40000);cfg.validate()
    agent=BellmanLookaheadDQN(cfg,seed,'cpu',net=DirectionQNet)
    env=GoalEnv(seed,True);env.agent=agent;agent.planning_env=env
    folder=WORK/f'L1_seed{seed}';folder.mkdir(exist_ok=False)
    curve=[];start=time.perf_counter();evaluation_queries=0
    class Progress:
        loss=None
        def step(self,*args):pass
    progress=Progress()
    def evaluate(state):
        nonlocal evaluation_queries
        before=agent.model_queries;metrics,_=assess(agent,True)
        evaluation_queries+=agent.model_queries-before
        row=dict(step=state['step'],updates=state['updates'],loss=progress.loss,
            training=dict(env.counts),exploration=dict(agent.stats),
            training_model_queries=agent.model_queries-evaluation_queries,**metrics)
        curve.append(row);(folder/'curve.json').write_text(json.dumps(curve,indent=2))
        print(folder.name,json.dumps(row),flush=True)
    result=train_q(env,agent,cfg,seed,evaluate,progress=progress)
    assert result['step']==40000 and result['updates']==7500 and len(result['replay'])==40000
    assert env.counts['walls']==0
    data=dict(name=folder.name,seed=seed,planning=True,config=asdict(cfg),network='66-256-256-4',
        seconds=time.perf_counter()-start,final=curve[-1],curve=curve,
        method='DQN + known-model one-step Bellman lookahead; uniform actual-transition replay',
        model_queries_training=agent.model_queries-evaluation_queries,model_queries_evaluation=evaluation_queries)
    torch.save(dict(online=agent.online.state_dict(),metadata=data),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(data,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args()
    if args.worker is not None:worker(args.worker);return
    if (WORK/'lookahead_protocol.json').exists():raise RuntimeError('Refusing to overwrite pilot')
    preflight()
    prior=json.loads((WORK/'protocol.json').read_text())
    cfg=json.loads(json.dumps(asdict(replace(TrainConfig(),steps=40000))));assert cfg==prior['config']
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest() for f in CORE}
    assert core==prior['core_sha256']
    protocol=dict(config=cfg,core_sha256=core,seeds=[42,43],validation_map_seeds=list(range(2000,2020)),
        new_training_steps=80000,controls='B0_seed42 and B0_seed43 from same-turn exact reproductions',
        method='known-model 1-step lookahead for greedy action selection, otherwise original masked DQN',
        replay='original uniform actual transitions; rejected balanced replay not used',
        model_requirements='current physical state, node coordinates and IDs, exact energy and transition/reward rules',
        model_queries_are_extra_compute=True,network_parameters_unchanged=True,
        variant_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['uav92/bellman_lookahead.py','tools/assess_lookahead.py','tools/compare_bellman_lookahead.py']})
    (WORK/'lookahead_protocol.json').write_text(json.dumps(protocol,indent=2))
    process_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1');running=[]
    for seed in (42,43):
        log=(WORK/f'L1_seed{seed}.log').open('w',encoding='utf-8')
        process=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(seed)],
            cwd=ROOT,env=process_env,stdout=log,stderr=subprocess.STDOUT)
        running.append((seed,process,log));print('START',seed,process.pid,flush=True)
    while running:
        remaining=[]
        for seed,process,log in running:
            code=process.poll()
            if code is None:remaining.append((seed,process,log))
            else:
                log.close();print('FINISH',seed,code,flush=True)
                if code:raise RuntimeError(f'lookahead seed{seed} failed')
        running=remaining;time.sleep(1)
    print('LOOKAHEAD_COMPARISON_FINISHED',flush=True)


if __name__=='__main__':main()
