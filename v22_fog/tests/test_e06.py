import unittest
import copy
import numpy as np
import torch
from unittest.mock import patch
from v22_fog.sense import SenseConfig, forecast, sectors, blocked, _dirs
from v22_fog.config import FogConfig
from v22_fog.networks import Actor,Critic
from v22_fog.batch import stack_frames, restore_env,snapshot_env
from v22_fog.fog_env import FogEnv
from v22_fog.polling import PollingState
from uav_cont.geometry import trajectory
from v22_fog.runner import Job


class SenseTests(unittest.TestCase):
    def test_equivalent(self):
        models=[]
        for arm in (None,'A','DE0','DE'):
            cfg=SenseConfig('bilinear',observation=arm) if arm else FogConfig('bilinear')
            self.assertEqual(cfg,FogConfig.from_json(cfg.to_json()))
            env=FogEnv(cfg,split='diagnostic',audit=True)
            frame,_=env.reset(seed=21000)
            vec,cov=stack_frames([frame])
            torch.manual_seed(42)
            a=Actor(cfg,'PPO')
            c=Critic(cfg)
            models.append((a(vec,cov),c(vec,cov)))
            self.assertEqual(Job(cfg).identity()['assistance']=='model_lookahead',arm=='DE')
            if arm:
                self.assertEqual(len(frame.vec),99)
                if arm=='A':
                    self.assertFalse(frame.vec[85:].any())
        for m in models[1:]:
            for v,w in zip(m,models[0]):
                torch.testing.assert_close(v,w,rtol=0,atol=1e-6)

    def test_no_prediction(self):
        with patch('v22_fog.sense.forecast',side_effect=AssertionError):
            for arm in ['A','DE0']:
                e=FogEnv(SenseConfig('bilinear',observation=arm),split='diagnostic')
                e.reset(seed=21002)
                e.step([1,1])

    def test_wall(self):
        p=np.array([3998.,2100.])
        np.testing.assert_allclose(blocked(p,np.array([4.,0.]),[.2,0],np.array([4000.,2100.])),[.16,0])
        e=FogEnv(SenseConfig('bilinear',observation='DE0'),split='diagnostic',audit=True)
        e.reset(seed=21000)
        v=e.step([-1,0])[0].vec
        self.assertLess(v[89],0)
        np.testing.assert_array_equal(restore_env(e,snapshot_env(e)).vec,v)
        self.assertEqual(e.reset(seed=21001)[0].vec[89],0)

    def test_static(self):
        cov=np.zeros((40,40),np.uint8)
        p=np.array([2000,2000])
        np.testing.assert_equal(sectors(p,cov),np.ones(8))
        cov[:,20:]=100
        self.assertEqual(sectors(p,cov)[0],0)
        self.assertEqual(sectors(p,cov)[4],1)
        np.testing.assert_allclose(sectors(p,np.rot90(cov,-1)),np.roll(sectors(p,cov),2))
        self.assertEqual(sectors(np.zeros(2),np.zeros_like(cov))[5],0)
        e=FogEnv(SenseConfig('bilinear',observation='DE0'),split='diagnostic')
        f=e.reset(seed=21003)[0]
        e.vel[:]=[10,10]
        e.poll.next_trigger_m=41
        np.testing.assert_equal(e._frame(e.visible()).vec[-8:],f.vec[-8:])

    def test_prediction(self):
        rng=np.random.default_rng(42)
        x,y=np.meshgrid(np.arange(50,4000,100),np.arange(50,4000,100))
        for pos,vel,rem,n in [([0,0],[0,0],.5,8),([3990,3999],[18,-2],0,8),
                              ([2050,3850],[-5,7],.2,4),([1200,1200],[0,0],0,1),
                              ([1600,1850],[-20,0],0,8)]:
            p,v=np.array(pos,float),np.array(vel,float)
            cov=rng.integers(0,101,(40,40),dtype=np.uint8)
            poll=PollingState(0 if rem==.5 else 31,100,rem,p.copy() if rem else None)
            got=forecast(p,v,cov,poll,n)
            expected=[]
            for u in _dirs:
                b=copy.deepcopy(poll)
                q,w=p.copy(),v.copy()
                union=np.zeros_like(cov,bool)
                for _ in range(n):
                    t,path,w,_=trajectory(q,w,u)
                    q=path[-1]
                    window=b.advance(t,path)
                    if window and window.q_end is not None:
                        def disk(pt):
                            return (x-pt[0])**2+(y-pt[1])**2<=600**2
                        union |= disk(window.q_start)&disk(window.q_end)
                expected.append((100-cov[union]).sum()/160000.)
            np.testing.assert_allclose(got,expected,atol=1e-10)
            self.assertEqual(poll.query_rem_s,rem)
            self.assertFalse(forecast(p,v,np.full_like(cov,100),poll,n).any())

    def test_hidden(self):
        for arm in ('A','DE0','DE'):
            e=FogEnv(SenseConfig('bilinear',observation=arm),split='diagnostic')
            f=e.reset(seed=21001)[0]
            g=e.reset(seed=21002)[0]
            np.testing.assert_array_equal(f.vec,g.vec)
            e.discovered[:]=True
            self.assertFalse(e._frame(e.visible()).vec[91:].any())
