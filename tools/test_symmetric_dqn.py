import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch
import numpy as np
import torch
from uav92.symmetric_dqn import SymmetricDQN,canonicalize,FEATURE_SWAP,ACTION_SWAP
from uav92.training_config import TrainConfig
from uav92.agents.dqn import DQN
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.goal_direction import encode_direction


class Tests(unittest.TestCase):
    def test_invariant_frame_and_invertible_action_mapping(self):
        env=UAVEnv();s,_=env.reset(targets=make_map(2011));s=encode_direction(s)
        a,swap=canonicalize(s);b,other=canonicalize(s[FEATURE_SWAP])
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(canonicalize(a)[0],a)
        batch,flags=canonicalize(np.stack([s,s[FEATURE_SWAP]]))
        np.testing.assert_array_equal(batch[0],batch[1])
        np.testing.assert_array_equal(ACTION_SWAP[ACTION_SWAP],np.arange(4))
        np.testing.assert_array_equal(canonicalize(s,False)[0],s)

    def test_physical_symmetry_reward_terminal_and_encoding(self):
        rng=np.random.default_rng(42)
        for radius in (0,50,75,100):
            a=UAVEnv(radius=radius);b=UAVEnv(radius=radius)
            targets=make_map(2011);a.reset(targets=targets);b.reset(targets=targets[:,::-1])
            for step in range(600):
                action=int(rng.integers(4))
                oa,ra,ta,ua,ia=a.step(action);ob,rb,tb,ub,ib=b.step(int(ACTION_SWAP[action]))
                self.assertEqual((ra,ta,ua),(rb,tb,ub));self.assertEqual(a.remaining,b.remaining)
                np.testing.assert_array_equal(encode_direction(oa)[FEATURE_SWAP],encode_direction(ob))
                if ta or ua:break

    def test_replay_action_labels_and_next_state_frame(self):
        env=UAVEnv();s,_=env.reset(targets=make_map(0));s=encode_direction(s)
        ns,*_=env.step(0);ns=encode_direction(ns)
        states=np.stack([s,s[FEATURE_SWAP]]);next_states=np.stack([ns,ns[FEATURE_SWAP]])
        actions=np.array([0,3]);r=np.array([1.,1.]);t=np.zeros(2);u=np.zeros(2)
        agent=SymmetricDQN(TrainConfig(),42,canonical=True)
        with patch.object(DQN,'update',return_value=.123) as update:
            self.assertEqual(agent.update((states,actions,r,next_states,t,u)),.123)
            cs,ca,cr,cns,ct,cu=update.call_args.args[0]
            np.testing.assert_array_equal(cs[0],cs[1]);np.testing.assert_array_equal(ca[0],ca[1])
            np.testing.assert_array_equal(cns[0],cns[1]);self.assertIs(cr,r);self.assertIs(ct,t)

    def test_world_exploration_is_unchanged(self):
        cfg=TrainConfig();a=SymmetricDQN(cfg,42,canonical=False);b=SymmetricDQN(cfg,42,canonical=True)
        env=UAVEnv();obs,_=env.reset(targets=make_map(0))
        # At epsilon=1 both agents must execute exactly the same WORLD actions.
        for _ in range(400):
            s=encode_direction(obs);aa=a.act(s,True,0);bb=b.act(s,True,0)
            self.assertEqual(aa,bb);obs,r,t,u,info=env.step(aa)
            if t or u:obs,_=env.reset(targets=make_map(0));a.reset_exploration();b.reset_exploration()

    def test_policy_neither_queries_model_nor_forces_goal_progress(self):
        env=UAVEnv();obs,_=env.reset(targets=make_map(0));obs=encode_direction(obs)
        canonical,swap=canonicalize(obs)
        moves=np.array([(1,0),(0,-1),(-1,0),(0,1)])
        away=int(np.argmin(moves@canonical[64:66]))
        class Fixed(torch.nn.Module):
            def forward(self,s):
                scores=torch.zeros((*s.shape[:-1],4));scores[...,away]=100
                return scores
        agent=SymmetricDQN(TrainConfig(),42,canonical=True,boundary=False);agent.online=Fixed()
        with patch.object(UAVEnv,'step',side_effect=AssertionError('No model stepping allowed during action selection')):
            action=agent.act(obs)
        self.assertEqual(action,int(ACTION_SWAP[away]) if swap else away)
        self.assertLess(float(moves[action]@obs[64:66]),0)


if __name__=='__main__':torch.set_num_threads(1);unittest.main()
