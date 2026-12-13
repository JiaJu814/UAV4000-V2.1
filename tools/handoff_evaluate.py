"""Portable evaluation of the accepted model-free DQN; never trains."""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import uav92.context_normalized_dqn as model_module
from uav92.context_normalized_dqn import ContextNormalizedDQN
from uav92.training_config import TrainConfig
from uav92.maps import make_map
from tools.assess_lookahead import assess


def main():
    parser=argparse.ArgumentParser(description='Only evaluate saved pure DQN weights; no training or model lookahead')
    parser.add_argument('--seed',type=int,choices=[42,43],default=43)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    checkpoint=ROOT/f'work/symmetric_dqn_4000m/N1_seed{args.seed}/weights.pt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    agent=ContextNormalizedDQN(TrainConfig(**saved['metadata']['config']),args.seed,'cpu')
    agent.online.load_state_dict(saved['online']);agent.online.eval()
    print('Mode: checkpoint evaluation only; pure DQN; zero transition-model queries',flush=True)
    print('Checkpoint:',checkpoint,flush=True)
    metrics,episodes=assess(agent,planning=False,serial=True)
    reference=saved['metadata']['final']
    matched={key:abs(value-reference[key])<1e-8 for key,value in metrics.items()}
    output=args.output or ROOT/f'analysis_outputs/seed{args.seed}'
    output.mkdir(parents=True,exist_ok=True)
    summary=dict(seed=args.seed,mode='evaluation only, no training',drone='DJI M4E',radius_m=0,
        map_seeds=list(range(2000,2020)),checkpoint=str(checkpoint.relative_to(ROOT)),
        imported_project=str(Path(model_module.__file__).resolve().parent),metrics=metrics,
        reference_match=matched,all_reference_metrics_match=all(matched.values()))
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (output/'per_map.json').write_text(json.dumps(episodes,indent=2),encoding='utf-8')
    episode=next(ep for ep in episodes if ep['map_seed']==2011)
    xy=np.asarray(episode['positions_grid'])*50;targets=make_map(2011)*50
    fig,ax=plt.subplots(figsize=(6,6),layout='constrained')
    ax.scatter(targets[:,0],targets[:,1],s=25,c='gray',label='Targets')
    ax.plot(xy[:,0],xy[:,1],lw=1.2,label='DQN path')
    ax.scatter([0],[0],marker='s',s=60,c='green',label='Base')
    ax.scatter([xy[-1,0]],[xy[-1,1]],facecolors='none',edgecolors='red',s=100,label='Final position')
    ax.set(xlim=(-80,4080),ylim=(-80,4080),xlabel='x (m)',ylabel='y (m)',
        title=f"M4E, 4000 m, seed {args.seed}, map 2011\n{episode['collected']}/20, return={episode['success']}, battery={episode['battery_pct']:.3f}%")
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'trajectory.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if not all(matched.values()):raise SystemExit('Result differs from saved reference; inspect summary.json')


if __name__=='__main__':main()
