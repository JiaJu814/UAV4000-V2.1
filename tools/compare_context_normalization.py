"""Two 40k-step pure DQN pilots; node input scale is the only change."""
import os,sys,json,time,argparse,hashlib,subprocess
from pathlib import Path
from dataclasses import replace,asdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uav92.context_normalized_dqn import ContextNormalizedDQN,NODE_SCALE
from uav92.training_config import TrainConfig
from uav92.train_q import train_q
from tools.compare_goal_direction import GoalEnv,preflight
from tools.compare_state_exploration import CORE
from tools.assess_lookahead import assess

WORK=ROOT/'work/symmetric_dqn_4000m'


def worker(seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cfg=replace(TrainConfig(),steps=40000);cfg.validate()
    agent=ContextNormalizedDQN(cfg,seed);env=GoalEnv(seed,True);env.agent=agent
    folder=WORK/f'N1_seed{seed}';folder.mkdir(exist_ok=False)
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
    state=train_q(env,agent,cfg,seed,evaluate,progress=progress)
    assert state['step']==40000 and state['updates']==7500 and len(state['replay'])==40000
    data=dict(name=folder.name,seed=seed,node_normalized=True,canonical=False,boundary=False,
        config=asdict(cfg),network='66-256-256-4',parameters=sum(p.numel() for p in agent.online.parameters()),
        node_scale=NODE_SCALE,transition_model_queries=0,seconds=time.perf_counter()-start,final=curve[-1],curve=curve)
    torch.save(dict(online=agent.online.state_dict(),metadata=data),folder/'weights.pt')
    (folder/'result.json').write_text(json.dumps(data,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args()
    if args.worker is not None:worker(args.worker);return
    if (WORK/'normalization_protocol.json').exists():raise RuntimeError('Refusing to overwrite pilot')
    preflight()
    prior=json.loads((WORK/'protocol.json').read_text())
    cfg=json.loads(json.dumps(asdict(replace(TrainConfig(),steps=40000))));assert cfg==prior['config']
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest() for f in CORE};assert core==prior['core_sha256']
    protocol=dict(config=cfg,core_sha256=core,seeds=[42,43],validation_map_seeds=list(range(2000,2020)),
        additional_training_steps=80000,change='multiply only fields4:64 by 1/sqrt(20)',
        node_scale=NODE_SCALE,controls='C0M0_seed42 and C0M0_seed43 from same-turn exact reproductions',
        unchanged='original DQN max over all4 actions, uniform replay, no planning/mask/canonical frame',
        variant_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['uav92/context_normalized_dqn.py','tools/compare_context_normalization.py']})
    (WORK/'normalization_protocol.json').write_text(json.dumps(protocol,indent=2))
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1');running=[]
    for seed in (42,43):
        log=(WORK/f'N1_seed{seed}.log').open('w',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(seed)],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        running.append((seed,proc,log));print('START',seed,proc.pid,flush=True)
    while running:
        remaining=[]
        for seed,proc,log in running:
            code=proc.poll()
            if code is None:remaining.append((seed,proc,log))
            else:
                log.close();print('FINISH',seed,code,flush=True)
                if code:raise RuntimeError(f'seed{seed} failed')
        running=remaining;time.sleep(1)
    print('NODE_NORMALIZATION_PILOT_FINISHED',flush=True)


if __name__=='__main__':main()
