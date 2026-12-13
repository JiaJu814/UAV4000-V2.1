"""Checks for the task's opt-in state/exploration changes."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from dataclasses import replace
from uav92.diagnostic_variants import nearest_first, PersistentDQN
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.training_config import TrainConfig
from tools.diagnose_dqn_factors import transform


class Tests(unittest.TestCase):
    def test_sort_preserves_information_and_ties(self):
        env=UAVEnv();obs,_=env.reset(targets=make_map(2000))
        obs[4:8]=[.125,0,0,.125]  # equal distance, preserve original order
        obs[44+3]=0;obs[10:12]=0
        before=obs.copy();after=nearest_first(obs)
        np.testing.assert_array_equal(before,obs)
        np.testing.assert_array_equal(after,transform(obs,True))
        np.testing.assert_array_equal(after[:4],before[:4])
        records=lambda x: sorted(tuple(v) for v in np.column_stack((x[4:44].reshape(20,2),x[44:64])))
        self.assertEqual(records(obs),records(after))
        env.mask[:]=0;home=nearest_first(env.obs())
        self.assertTrue((home[4:]==0).all())  # no fake target or collection mask

    def test_persistence_reset_and_eval(self):
        cfg=replace(TrainConfig(),epsilon_start=1,epsilon_end=1)
        agent=PersistentDQN(cfg,42)
        env=UAVEnv();obs,_=env.reset(targets=make_map(2000))
        # Interior block: same direction for exactly eight training steps.
        env.pos=(40,40);obs=env.obs();actions=[]
        for i in range(8):
            actions.append(agent.act(obs,True,i))
            left=agent.left;agent.act(obs,False)
            self.assertEqual(left,agent.left)
            obs,*_=env.step(actions[-1])
        self.assertEqual(len(set(actions)),1);self.assertEqual(agent.left,0)
        self.assertEqual(agent.stats['random_steps'],8)
        agent.reset_exploration();self.assertIsNone(agent.direction)
        env.pos=(0,0);obs=env.obs()
        for step in range(1000):
            a=agent.act(obs,True,step)
            self.assertIn(a,agent._valid(obs))
            # Reset before task terminal; persistence reset is explicit.
            if env.steps>=400:obs,_=env.reset(targets=make_map(2000));agent.reset_exploration()
            else:obs,*_=env.step(a)

    def test_block_mode_has_no_length_bias(self):
        cfg=replace(TrainConfig(),epsilon_start=.5,epsilon_end=.5)
        agent=PersistentDQN(cfg,42)
        env=UAVEnv();obs,_=env.reset(targets=make_map(2000));env.pos=(40,40);obs=env.obs()
        for step in range(16000):agent.act(obs,True,step)
        self.assertLess(abs(agent.stats['random_steps']/16000-.5),.04)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
