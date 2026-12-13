import sys,unittest,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uav92.bellman_lookahead import BellmanLookaheadDQN,physical_copy
from uav92.goal_direction import DirectionQNet,encode_direction
from uav92.training_config import TrainConfig
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.boundary_policy import constrain
from tools.compare_goal_direction import GoalEnv


class Tests(unittest.TestCase):
    def test_model_no_side_effects_and_exact_transition(self):
        env=GoalEnv(43,True);env.reset(targets=make_map(2011));env.pos=(80,47)
        before=copy.deepcopy(env.__dict__)
        for a in range(4):
            trial=physical_copy(env);other=physical_copy(env)
            obs,r,t,u,info=trial.step(a);o2,r2,t2,u2,i2=other.step(a)
            np.testing.assert_array_equal(obs,o2);self.assertEqual((r,t,u,info),(r2,t2,u2,i2))
        self.assertEqual(env.pos,before['pos']);self.assertEqual(env.remaining,before['remaining'])
        self.assertEqual(env.counts,before['counts']);np.testing.assert_array_equal(env.mask,before['mask'])

    def test_scores_match_manual_bellman_and_batch(self):
        agent=BellmanLookaheadDQN(TrainConfig(),43,net=DirectionQNet)
        envs=[UAVEnv() for _ in range(2)]
        for i,e in enumerate(envs):e.reset(targets=make_map(2011+i))
        envs[0].pos=(80,47)
        score=agent.scores_for_envs(envs)
        self.assertTrue(np.isneginf(score[0,0]))
        for i,e in enumerate(envs):
            np.testing.assert_allclose(score[i],agent.scores_for_envs([e])[0],atol=1e-6)
            for a in np.flatnonzero(np.isfinite(score[i])):
                trial=physical_copy(e);obs,r,t,u,info=trial.step(int(a));ns=torch.tensor(encode_direction(obs))
                with torch.no_grad():v=float(constrain(agent.online(ns),ns).max())
                self.assertAlmostEqual(score[i,a],r+.99*(not t)*v,places=6)
        agent.planning_env=envs[0]
        self.assertEqual(agent.act(encode_direction(envs[0].obs())),int(score[0].argmax()))

    def test_terminal_has_no_bootstrap(self):
        env=UAVEnv();env.reset(targets=make_map(0));env.remaining=1
        agent=BellmanLookaheadDQN(TrainConfig(),43,net=DirectionQNet)
        scores=agent.scores_for_envs([env])[0]
        for a in np.flatnonzero(np.isfinite(scores)):
            trial=physical_copy(env);obs,r,t,u,info=trial.step(int(a));self.assertTrue(t)
            self.assertEqual(scores[a],r)


if __name__=='__main__':torch.set_num_threads(1);unittest.main()
