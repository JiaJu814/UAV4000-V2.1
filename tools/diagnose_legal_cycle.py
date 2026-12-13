"""Counterfactual one-step Q diagnosis and exact training replay reproduction."""
import sys,json,copy,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.compare_boundary_fix import make_agent
from tools.compare_goal_direction import GoalEnv,EvaluationAdapter
from tools.diagnose_dqn_factors import assess
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.goal_direction import encode_direction
from uav92.boundary_policy import constrain,legal_mask
from uav92.train_q import train_q

WORK=ROOT/'work/legal_cycle_4000m'


def state_evidence(agent,env):
    s=encode_direction(env.obs());st=torch.tensor(s,dtype=torch.float32)
    with torch.no_grad():q=agent.online(st).numpy()
    actions=[]
    for a in range(4):
        trial=copy.deepcopy(env);obs,r,t,u,info=trial.step(a);ns=encode_direction(obs)
        with torch.no_grad():nq=constrain(agent.online(torch.tensor(ns)),torch.tensor(ns));nv=float(nq.max())
        target=r+agent.cfg.gamma*(1-t)*nv
        actions.append(dict(action=a,legal=not bool(info['hit_wall']),position_grid=trial.pos,
            reward=r,shaping=info['reward_terms']['shaping'],q=float(q[a]),
            next_max_q=nv,td_target=target,td_residual=target-float(q[a])))
    return dict(position_grid=env.pos,step=env.steps,direction=s[64:].tolist(),state=s.tolist(),
                chosen=agent.act(s),actions=actions)


def locate_cycle(agent):
    env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(2011));found=[]
    while True:
        a=agent.act(encode_direction(obs))
        if env.steps>300 and env.pos in ((80,47),(79,47)):
            found.append(state_evidence(agent,env))
            if len(found)==3:break
        obs,r,t,u,info=env.step(a)
        if t or u:break
    assert len(found)==3
    assert found[0]['position_grid']==found[2]['position_grid']
    return found


def coverage(replay,evidence,agent):
    transitions=replay.buf[:len(replay)]
    states=np.stack([x[0] for x in transitions]);actions=np.array([x[1] for x in transitions]);rewards=np.array([x[2] for x in transitions])
    xy=np.rint(states[:,:2]*80).astype(int);mask=states[:,44:64];directions=states[:,64:66]
    records=[]
    for row in evidence[:2]:
        goal=np.array(row['state']);targetxy=np.rint(goal[:2]*80).astype(int)
        samepos=np.all(xy==targetxy,axis=1)
        samedir=np.all(directions==goal[64:],axis=1)
        samecollection=(mask==goal[44:64]).all(axis=1)
        # Mask count, rather than slot identities, is meaningful after sorting.
        samecount=(mask.sum(axis=1)==goal[44:64].sum())
        variants=dict(same_position=samepos,same_position_and_direction=samepos&samedir,
            same_position_direction_count=samepos&samedir&samecount)
        details={}
        for name,v in variants.items():
            details[name]=dict(total=int(v.sum()),actions=[int((v&(actions==a)).sum()) for a in range(4)])
        # A full continuous-state match should be checked separately; position
        # and direction matches do not imply matching target layouts or energy.
        exact=np.all(np.isclose(states,goal,atol=1e-7,rtol=0),axis=1)
        details['exact_state_matches']=int(exact.sum())
        records.append(dict(position_grid=row['position_grid'],coverage=details))
    signs=sorted({tuple(map(int,d)) for d in directions})
    counts=[dict(direction=d,states=int(np.all(directions==d,axis=1).sum())) for d in signs]
    return dict(transitions=len(transitions),collecting_transitions=int((rewards>5).sum()),
                direction_counts=counts,failure_state_coverage=records)


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);WORK.mkdir(exist_ok=True)
    if (WORK/'diagnosis.json').exists():raise RuntimeError('Do not overwrite completed diagnosis')
    old=torch.load(ROOT/'work/boundary_fix_4000m/M1_seed43/weights.pt',map_location='cpu',weights_only=False)
    model=make_agent(True,43);model.online.load_state_dict(old['online'])
    evidence=locate_cycle(model)
    print('Q_EVIDENCE',json.dumps(evidence),flush=True)
    # Exactly repeat the same bounded training to inspect its replay. This is
    # diagnostic reproduction, not checkpoint continuation or a new setting.
    agent=make_agent(True,43);env=GoalEnv(43,True);env.agent=agent;curve=[]
    def evaluate(state):
        metrics=assess(EvaluationAdapter(agent,True));curve.append(dict(step=state['step'],**metrics))
        print('REPRO',state['step'],json.dumps(metrics),flush=True)
    state=train_q(env,agent,agent.cfg,43,evaluate)
    assert all(torch.equal(v,old['online'][k]) for k,v in agent.online.state_dict().items())
    replay=state['replay'];cov=coverage(replay,evidence,agent)
    # Save replay for audit, not to feed any candidate or validation-state data.
    items=replay.buf[:len(replay)]
    np.savez_compressed(WORK/'reproduced_replay.npz',s=np.stack([x[0] for x in items]),a=[x[1] for x in items],
                        r=[x[2] for x in items],ns=np.stack([x[3] for x in items]),
                        terminated=[x[4] for x in items],truncated=[x[5] for x in items])
    result=dict(config=asdict(agent.cfg),seed=43,map_seed=2011,weights_exactly_reproduced=True,
        diagnostic_training_steps=40000,updates=state['updates'],evidence=evidence,coverage=cov,curve=curve)
    (WORK/'diagnosis.json').write_text(json.dumps(result,indent=2))
    print('COVERAGE',json.dumps(cov),flush=True)


if __name__=='__main__':main()
