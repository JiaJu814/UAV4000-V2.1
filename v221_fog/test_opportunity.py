"""Diagnostic maps only. Explicit fixed actions, no learning."""
import unittest
import numpy as np
from v22_fog.fog_env import FogEnv
from v22_fog.config import FogConfig
from .opportunity import Opportunity


def chord(p,x,ask):
    p.choose(ask)
    return p.advance(np.array([0.,2.5]),np.array([[0.,0.],[float(x),0.]]))


class OpportunityTest(unittest.TestCase):
    def test_control(self):
        p=Opportunity()
        with self.assertRaises(RuntimeError):
            p.advance(None,None)
        with self.assertRaises(TypeError):
            p.choose(1)
        p.choose(False)
        with self.assertRaises(RuntimeError):
            p.choose(True)

    def test_carry(self):
        p=Opportunity()
        self.assertEqual(chord(p,50,False).duration,.5)
        self.assertIsNone(p.used)
        self.assertEqual(chord(p,50,True).duration,0)
        self.assertTrue(p.used)
        self.assertEqual(chord(p,0,False).duration,.5)
        self.assertIsNone(p.used)
        self.assertIsNone(chord(p,50,True))
        self.assertIsNone(chord(p,50,False))
        self.assertFalse(p.used)
        self.assertIsNone(chord(p,0,True))
        self.assertEqual((p.distance_m,p.next_trigger_m,p.query_rem_s,p.opportunities,p.skipped),(200,300,0,2,1))
        self.assertIsNone(chord(p,50,False))
        self.assertIsNotNone(chord(p,50,True))

    def test_midstep(self):
        for ask in (True,False):
            p=Opportunity()
            chord(p,45,False)
            chord(p,45,False)
            w=chord(p,50,ask)
            if ask:
                self.assertEqual((w.start_s,w.end_s),(.5,1.))
            else:
                self.assertIsNone(w)
                self.assertIsNone(p.q_start)
            self.assertEqual((p.distance_m,p.next_trigger_m),(140,200))

    def test_busy_receiver(self):
        # Synthetic in-range backlog, no learned action and no map changes.
        for ask in (True,False):
            e=FogEnv(FogConfig('bilinear'),split='diagnostic')
            e.reset(seed=21000)
            e.poll=Opportunity(distance_m=90.,query_rem_s=0.,q_start=None)
            e.poll.choose(ask)
            # Keep a distant node unseen, all other peers already served.
            far=int(np.linalg.norm(e._targets-e._targets[0],axis=1).argmax())
            self.assertGreater(np.linalg.norm(e._targets[far]-e._targets[0]),650.)
            e.discovered[:]=True
            e.discovered[far]=False
            e.left_s[0]=10.
            a=e._targets[0].copy()
            b=a+np.where(a[0]<2000,1.,-1.)*np.array([50.,0.])
            rx,q,answered,cells,found=e._link(np.array([0.,2.5]),np.array([a,b]),np.array([50.]))
            self.assertAlmostEqual(rx,2. if ask else 2.5)
            self.assertEqual(q,.5 if ask else 0.)
            self.assertEqual(answered,ask)
            self.assertAlmostEqual(e.left_s[0],10.-rx)
            if not ask:
                self.assertEqual((cells,found),(0,0))

    def test_fixed_paths(self):
        for seed in range(21000,21005):
            envs=[FogEnv(FogConfig('bilinear'),split='diagnostic') for _ in range(3)]
            for e in envs:
                e.reset(seed=seed)
            orig,always,skip=envs
            always.poll=Opportunity()
            skip.poll=Opportunity()
            for j in range(120):
                theta=.35+j*.025
                a=np.array([np.cos(theta),np.sin(theta)])*.84
                always.poll.choose(True)
                skip.poll.choose(False)
                x,y,z=[e.step(a) for e in envs]
                for u,v in zip(x[0],y[0]):
                    np.testing.assert_array_equal(u,v)
                self.assertEqual(x[1:4],y[1:4])
                for name in ('pos','vel','remaining','rx_s','query_s','left_s','discovered','covered_cells','query_energy_j'):
                    np.testing.assert_array_equal(getattr(orig,name),getattr(always,name))
                np.testing.assert_array_equal(orig.pos,skip.pos)
                for name in ('distance_m','next_trigger_m'):
                    self.assertEqual(getattr(always.poll,name),getattr(skip.poll,name))
                if j==0:
                    baseline=(skip.covered_cells,skip.query_energy_j,skip.discovered.copy())
                self.assertEqual(skip.query_s,.5)
                self.assertEqual((skip.covered_cells,skip.query_energy_j),baseline[:2])
                np.testing.assert_array_equal(skip.discovered,baseline[2])
                self.assertFalse(z[2] or z[3])
            self.assertGreater(skip.poll.skipped,0)
            self.assertEqual(skip.poll.skipped,always.poll.opportunities)
            print(f'{seed},{always.poll.opportunities},{always.query_s},{skip.query_s},{always.rx_s},{skip.rx_s}')


if __name__=='__main__':
    unittest.main()
