import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
from uav92.config import GRID_SIZE, STEP_M, environment_config
from uav92.maps import make_map, TRAIN_SEEDS, TEST_SEEDS
from uav92.uav_env import UAVEnv
from uav92.training_config import TrainConfig
from uav92.train_eval import execute, DEFAULT_OUTPUT, jobs
from uav92.agents.dqn import DQN
from uav92.checkpoint import save

class TestMapGeometry(unittest.TestCase):
    def test_all_maps_unique_in_bounds(self):
        self.assertEqual((GRID_SIZE-1)*STEP_M,4000)
        for seed in (*TRAIN_SEEDS,*TEST_SEEDS):
            targets=make_map(seed)
            self.assertEqual(len(np.unique(targets,axis=0)),20)
            self.assertFalse(np.any(np.all(targets==0,axis=1)))
            self.assertTrue(np.all((targets>=0)&(targets<GRID_SIZE)))

    def test_boundaries_and_normalization(self):
        env=UAVEnv()
        env.reset(seed=42)
        for _ in range(GRID_SIZE-1):obs,*_=env.step(0)
        self.assertEqual(env.pos,(GRID_SIZE-1,0))
        self.assertEqual(obs[0],1)
        self.assertEqual(env.step(0)[-1]['hit_wall'],True)
        self.assertEqual(env.pos,(GRID_SIZE-1,0))
        self.assertEqual(env.pos[0]*STEP_M,4000)
        bad=make_map(42);bad[0]=[GRID_SIZE,0]
        with self.assertRaisesRegex(ValueError,'outside'):
            env.reset(targets=bad)

    def test_old_geometry_checkpoint_rejected(self):
        cfg=TrainConfig()
        env=UAVEnv();obs,_=env.reset(seed=42)
        meta=dict(drone='DJI M4E',radius=0,algorithm='DQN',seed=42,
                  config=asdict(cfg),device='cpu',environment=dict(grid_size=9,step_m=50.0,
                      coordinate_span_m=400.0,n_targets=20,radii=[0,50,75,100]))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'old.pt'
            save(checkpoint,env,DQN(cfg,42),dict(obs=obs,step=10,updates=1),meta)
            with self.assertRaisesRegex(ValueError,'meta mismatch'):
                execute(jobs()[0],Path(directory)/'new',resume=checkpoint)

    def test_old_results_not_counted_complete(self):
        from tools import continuous_uav92 as queue
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/DEFAULT_OUTPUT/'old';folder.mkdir(parents=True)
            meta=dict(drone='DJI M4E',radius=0,algorithm='DQN',seed=42,
                      config=dict(steps=500000))
            (folder/'config.json').write_text(json.dumps(meta))
            (folder/'eval_latest.json').write_text('{}')
            (folder/'train_log.csv').write_text('step\n500000\n')
            with patch.object(queue,'ROOT',root):
                self.assertEqual(queue.completed_folders(jobs()),{})
                meta['environment']=environment_config()
                (folder/'config.json').write_text(json.dumps(meta))
                self.assertEqual(set(queue.completed_folders(jobs())),{0})

