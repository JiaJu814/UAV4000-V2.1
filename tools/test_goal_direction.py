import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from uav92.goal_direction import encode_direction,DirectionQNet
from uav92.diagnostic_variants import nearest_first,PersistentDQN
from uav92.agents.dqn import DQN
from uav92.agents.networks import QNet
from uav92.training_config import TrainConfig
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.reward import nearest


class TestDirection(unittest.TestCase):
    def test_direction_matches_physical_target(self):
        rng=np.random.default_rng(7)
        for seed in range(15):
            env=UAVEnv();env.reset(targets=make_map(seed))
            for _ in range(20):
                env.pos=tuple(rng.integers(0,81,2));env.mask=rng.integers(0,2,20,dtype=np.int8)
                obs=env.obs();before=obs.copy();new=encode_direction(obs)
                target=nearest(env.pos,env.targets,env.mask)
                np.testing.assert_array_equal(new[64:],np.sign(np.array(target)-env.pos))
                np.testing.assert_array_equal(new[:64],nearest_first(obs))
                np.testing.assert_array_equal(obs,before)
                np.testing.assert_array_equal(encode_direction(obs,False)[64:],0)

    def test_tie_collection_and_base(self):
        env=UAVEnv();env.reset(targets=make_map(0));env.pos=(40,40)
        env.mask[:]=0;env.mask[:2]=1;env.targets[:2]=[(41,40),(40,41)]
        np.testing.assert_array_equal(encode_direction(env.obs())[64:],[1,0])
        env.mask[0]=0
        np.testing.assert_array_equal(encode_direction(env.obs())[64:],[0,1])
        env.mask[:]=0
        np.testing.assert_array_equal(encode_direction(env.obs())[64:],[-1,-1])
        env.pos=(0,0)
        np.testing.assert_array_equal(encode_direction(env.obs())[64:],[0,0])
        self.assertTrue((encode_direction(env.obs())[44:64]==0).all())

    def test_network_and_default_persistence_compatibility(self):
        net=DirectionQNet();self.assertEqual(tuple(net(torch.zeros(3,66)).shape),(3,4))
        self.assertEqual(sum(p.numel() for p in net.parameters())-
                         sum(p.numel() for p in QNet().parameters()),512)
        cfg=TrainConfig();a=PersistentDQN(cfg,42);b=PersistentDQN(cfg,42,net=QNet)
        for x,y in zip(a.online.parameters(),b.online.parameters()):torch.testing.assert_close(x,y)
        c=PersistentDQN(cfg,42,net=DirectionQNet);d=DQN(cfg,42,net=DirectionQNet)
        for x,y in zip(c.online.parameters(),d.online.parameters()):torch.testing.assert_close(x,y)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
