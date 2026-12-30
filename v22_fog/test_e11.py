import inspect
import unittest
from unittest.mock import patch
import numpy as np
from .e11 import CLUSTER, DEV, AuditEnv, layout, episode, map_hashes
from .e11_metrics import Audit, flags, hit_h, reward_parts
from .e11_policy import FrontierPolicy, Fixed, ask
from .observation import VisibleNodes


class Tests(unittest.TestCase):
    def test_partition(self):
        for lo, hi in [(21000,21049),(23000,23049),(26000,26099),(100000,109999),
                       (137000,137019),(141000,141039)]:
            self.assertFalse(set(CLUSTER).intersection(range(lo,hi+1)))
        for seed in CLUSTER:
            self.assertEqual(map_hashes(*layout(seed)[:2]), map_hashes(*layout(seed)[:2]))
        with self.assertRaises(ValueError):
            layout(DEV[0])

    def test_public_only(self):
        z = np.zeros(2)
        n = VisibleNodes(np.array([],int),np.empty((0,2)),np.array([]),0)
        cov = np.zeros((40,40))
        policy = FrontierPolicy()
        self.assertFalse(hasattr(policy,'__dict__'))
        for obj in (FrontierPolicy,Fixed,ask):
            for name in ('_targets','_required','env.', 'self.index','discovered'):
                self.assertNotIn(name,inspect.getsource(obj))
        self.assertTrue(np.linalg.norm(policy.act(z,z,n,cov,600,600)) > 0)
        a,b = Fixed(600,600), Fixed(600,600,True)
        np.testing.assert_equal(a.act(z,z,n), b.act(z,z,n))
        end = n._replace(found=20)
        np.testing.assert_equal(b.act(z,z,end),z)
        self.assertEqual([bool(ask(q,z,cov,n)) for q in range(4)], [True]*4)
        n = VisibleNodes(np.array([1]),np.array([z]),np.array([3]),1)
        self.assertEqual([bool(ask(q,z,cov+100,n)) for q in range(4)],[True,False,False,False])
        cov[:] = 100
        cov[0,0] = 99
        self.assertTrue(ask(1,z,cov,n))
        self.assertFalse(ask(2,z,cov,n))

    def test_windows(self):
        a = Audit()
        z = np.zeros(2)
        for k in range(451):
            a.record(z,z,None,10,5,1,5 if k in (0,119,120,450) else 0,k*2.5+.5)
        r,w = a.summary([z]*452)
        self.assertEqual([v['n'] for v in w],[120,120,120,91])
        self.assertEqual(w[0]['repeat'],.8)
        self.assertEqual(w[0]['speed'],4)
        self.assertEqual((r['t10'],r['t15'],r['t20'],r['s20'],r['D20_450']),(120,121,451,1125.5,0))
        self.assertEqual(flags(20,20,'timeout')['W'],0)
        self.assertEqual(flags(20,20,'timeout')['F'],1)
        self.assertEqual(flags(20,19,'timeout')['D20'],1)
        self.assertEqual(flags(19,19,'timeout')['D20'],0)
        self.assertEqual(flags(20,20,'success')['W'],1)
        self.assertTrue(hit_h([[1,1,3,0,0]]*40))
        self.assertFalse(hit_h([[1,1,4,0,0]]*40))

    def test_reward(self):
        env = AuditEnv('dev')
        env.reset(seed=23000)
        for _ in range(15):
            _,r,_,_,i = env.step([1,0])
            self.assertAlmostEqual(r,sum(reward_parts(i).values()))

    def test_split_service(self):
        for scene,expected in [('dev',1.),('split',0.)]:
            e = AuditEnv(scene)
            e.reset(seed=23000)
            e.discovered[0] = True
            e.left_s[0] = 2.
            p = e._targets[0]+[400.,0.]
            self.assertEqual(e._receive(np.array([0.,1.]),np.array([p,p])),expected)

    def test_corrected_identity(self):
        from .e11_identity import archived
        for seed in DEV:
            xy, seconds, native = archived(seed)
            self.assertTrue((abs(seconds-native) <= np.spacing(native)).all())
            self.assertEqual(map_hashes(xy,seconds),
                             map_hashes(*AuditEnv('dev',exact=True)._load_map(seed)))

    def test_counterfactual_no_carry(self):
        from v221_fog.opportunity import Opportunity
        env = AuditEnv('dev',exact=True)
        env.reset(seed=23001)
        env.poll = Opportunity()
        env.poll.choose(False)
        _,_,_,_,first = env.step([1.,0.])
        self.assertTrue(first['query_completed'])  # mandatory even with skip intent
        for _ in range(6):
            before = env.visible().found, env.covered_cells, env.query_s
            env.poll.choose(False)
            env.step([1.,0.])
            if env.poll.used is False:
                self.assertEqual(before,(env.visible().found,env.covered_cells,env.query_s))
                self.assertEqual(env.poll.query_rem_s,0.)
                break
        else:
            self.fail('no 100 m trigger')

    def test_closed_loop_missed_node(self):
        step = AuditEnv.step
        for scene, seed, arm in [('dev',23027,'Q2'), ('cluster',211007,'Q3')]:
            with self.subTest(scene=scene, seed=seed, arm=arm):
                base, _, _, trace = episode(scene,seed,'P0',exact=True)
                replay, _, _, _ = episode(scene,seed,'T0',trace['actions'],exact=True)
                self.assertEqual(replay, dict(base,arm='T0'))
                self.assertEqual((base['found_nodes'],base['reason']), (20,'success'))
                skips = []

                def checked_step(env, action):
                    before = env.visible().found, env.covered_cells, env.query_s
                    result = step(env,action)
                    if env.steps > base['steps']:
                        self.assertEqual(result[-1]['phase_start'], 'explore')
                    if env.poll.used is False:
                        skips.append(env.steps)
                        self.assertEqual(before, (env.visible().found, env.covered_cells, env.query_s))
                    return result

                # Closed loop receives no P0 tape. Check search continues past P0 landing.
                with patch.object(AuditEnv,'step',checked_step):
                    row, _, _, _ = episode(scene,seed,arm,exact=True)
                self.assertGreater(len(skips),1)
                self.assertEqual(row['skipped'],len(skips))
                self.assertEqual((row['found_nodes'],row['reason']), (19,'energy'))
                self.assertGreater(row['steps'],base['steps'])
