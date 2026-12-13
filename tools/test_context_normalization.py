import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch
import numpy as np
import torch
from uav92.context_normalized_dqn import ContextNormalizedDQN,normalize_nodes,NODE_SCALE
from uav92.agents.dqn import DQN
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.goal_direction import encode_direction
from uav92.training_config import TrainConfig


class Tests(unittest.TestCase):
    def test_scaling_preserves_other_fields_and_input(self):
        env=UAVEnv();s,_=env.reset(targets=make_map(0));s=encode_direction(s);before=s.copy()
        n=normalize_nodes(s)
        np.testing.assert_array_equal(s,before)
        np.testing.assert_array_equal(n[:4],s[:4]);np.testing.assert_array_equal(n[64:],s[64:])
        np.testing.assert_allclose(n[4:64]/NODE_SCALE,s[4:64],rtol=1e-6,atol=1e-7)

    def test_td_batch_reward_action_and_done_unchanged(self):
        env=UAVEnv();s,_=env.reset(targets=make_map(0));ns,*_=env.step(0)
        s=np.array([encode_direction(s)]);ns=np.array([encode_direction(ns)])
        a=np.array([0]);r=np.array([-1.]);t=np.zeros(1);u=np.zeros(1)
        agent=ContextNormalizedDQN(TrainConfig(),42)
        with patch.object(DQN,'update',return_value=.123) as update:
            agent.update((s,a,r,ns,t,u));batch=update.call_args.args[0]
        np.testing.assert_array_equal(batch[0],normalize_nodes(s));np.testing.assert_array_equal(batch[3],normalize_nodes(ns))
        for index,original in [(1,a),(2,r),(4,t),(5,u)]:self.assertIs(batch[index],original)

    def test_no_model_queries_no_goal_action_filter(self):
        env=UAVEnv();s,_=env.reset(targets=make_map(0));s=encode_direction(s)
        moves=np.array([(1,0),(0,-1),(-1,0),(0,1)]);away=int(np.argmin(moves@s[64:]))
        class Fixed(torch.nn.Module):
            def forward(self,s):
                out=torch.zeros((*s.shape[:-1],4));out[...,away]=100;return out
        agent=ContextNormalizedDQN(TrainConfig(),42);agent.online=Fixed()
        with patch.object(UAVEnv,'step',side_effect=AssertionError('No model queries')):
            self.assertEqual(agent.act(s),away)
            np.testing.assert_array_equal(agent.act_batch([s,s]),[away,away])


if __name__=='__main__':torch.set_num_threads(1);unittest.main()
