"""Isolated numerical checks. No UAV experiment or saved weights are updated."""
import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from uav92.agents.dqn import DQN
from uav92.agents.replay import Replay
from uav92.training_config import TrainConfig

class ConstantQ(nn.Module):
    def __init__(self):
        super().__init__();self.values=nn.Parameter(torch.tensor([1.,2.,3.,4.]))
    def forward(self,x):return self.values.expand(*x.shape[:-1],4)

class TestDQNMath(unittest.TestCase):
    def test_terminal_and_truncated_bellman_targets(self):
        agent=DQN(TrainConfig(),42,net=ConstantQ)
        batch=(np.zeros((3,64)),np.array([0,1,2]),np.array([7.,7.,7.]),
               np.zeros((3,64)),np.array([True,False,False]),np.array([False,True,False]))
        original=nn.functional.smooth_l1_loss;captured=[]
        def capture(pred,target):
            captured.append(target.detach().clone());return original(pred,target)
        before=agent.target.values.detach().clone()
        with patch('uav92.agents.dqn.nn.functional.smooth_l1_loss',side_effect=capture):
            agent.update(batch)
        torch.testing.assert_close(captured[0],torch.tensor([7.,10.96,10.96]))
        self.assertIsNone(agent.target.values.grad)
        self.assertTrue(torch.equal(agent.target.values,before))
        self.assertFalse(torch.equal(agent.online.values,before))
        agent.sync();self.assertTrue(torch.equal(agent.online.values,agent.target.values))

    def test_replay_isolated_copies_and_end_flags(self):
        replay=Replay(4,42);s=np.ones(64);ns=np.ones(64)*2
        replay.add(s,0,3.,ns,True,False)
        s[:]=9;ns[:]=9
        state,action,reward,next_state,term,trunc=replay.sample(1)
        np.testing.assert_array_equal(state,np.ones((1,64)))
        np.testing.assert_array_equal(next_state,np.ones((1,64))*2)
        self.assertTrue(term[0]);self.assertFalse(trunc[0])

    def test_synthetic_terminal_task_learns_correct_action(self):
        old=torch.get_num_threads();torch.set_num_threads(1)
        try:
            agent=DQN(replace(TrainConfig(),q_lr=.001),42)
            actions=np.tile(np.arange(4),16)
            rewards=np.where(actions==0,1.,-1.)
            batch=(np.zeros((64,64)),actions,rewards,np.zeros((64,64)),
                   np.ones(64,dtype=bool),np.zeros(64,dtype=bool))
            first=agent.update(batch)
            for _ in range(199):last=agent.update(batch)
            self.assertLess(last,first*.01)
            self.assertEqual(agent.act(np.zeros(64)),0)
        finally:torch.set_num_threads(old)

if __name__=='__main__':unittest.main()
