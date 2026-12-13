import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from uav92.boundary_policy import BoundaryPersistentDQN,legal_mask
from uav92.goal_direction import DirectionQNet,encode_direction
from uav92.geometry import move
from uav92.config import GRID_SIZE
from uav92.training_config import TrainConfig
from uav92.uav_env import UAVEnv
from uav92.maps import make_map


class Fixed(nn.Module):
    def forward(self,s):
        return torch.tensor([100.,3.,2.,4.],device=s.device).expand(*s.shape[:-1],4)


class TestBoundary(unittest.TestCase):
    def test_masks_match_environment_all_cells(self):
        xy=np.array([(x,y) for x in range(GRID_SIZE) for y in range(GRID_SIZE)])
        states=torch.zeros((len(xy),66));states[:,:2]=torch.tensor(xy/(GRID_SIZE-1),dtype=torch.float32)
        masks=legal_mask(states).numpy()
        for point,mask in zip(xy,masks):
            for a in range(4):self.assertEqual(bool(mask[a]),not move(tuple(point),a)[1])
        self.assertTrue(masks.any(axis=1).all())

    def test_action_and_td_target_mask(self):
        agent=BoundaryPersistentDQN(TrainConfig(),43,net=DirectionQNet)
        agent.online=Fixed();agent.target=Fixed()
        states=np.zeros((3,66),dtype=np.float32);states[:,:2]=[(1,.5),(.5,.5),(0,0)]
        self.assertEqual(agent.act(states[0]),3)  # illegal east excluded
        self.assertEqual(agent.act(states[1]),0)  # all interior values unchanged
        np.testing.assert_array_equal(agent.act_batch(states),[3,0,0])
        torch.testing.assert_close(agent.next_value(torch.tensor(states)),torch.tensor([4.,100.,100.]))
        agent.random_mode=False;agent.left=1
        self.assertEqual(agent.act(states[0],True,100000),3)  # greedy block uses hook

    def test_random_and_greedy_modes_never_leave_map(self):
        agent=BoundaryPersistentDQN(TrainConfig(),43,net=DirectionQNet)
        env=UAVEnv();obs,_=env.reset(targets=make_map(2011))
        for step in range(1400):
            encoded=encode_direction(obs);action=agent.act(encoded,True,step*200)
            self.assertTrue(bool(legal_mask(torch.tensor(encoded))[action]))
            obs,r,t,u,info=env.step(action);self.assertFalse(info['hit_wall'])
            if t or u:obs,_=env.reset(targets=make_map(2011));agent.reset_exploration()


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
