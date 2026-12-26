import json
import unittest
import numpy as np
from v22_fog.reward import StepGoal
from .history import RadioHistory, Reply
from .feedback import public_reward


class Boundary(unittest.TestCase):
    def test_mirror(self):
        outputs=[]
        legacy=[]
        for hidden in (np.array([100.,0.]),np.array([0.,100.])):
            h=RadioHistory()
            # Equal range and public events. Synthetic signal, not a path loss model.
            h.complete(.5,(0.,0.),[Reply(6,-float(np.linalg.norm(hidden)),2.)])
            r=public_reward(k_done=0,step_energy_j=100.,hit_wall=False,terminal=0.,
                            dt_rx_s=0.,query_completed=True,new_cells=40,new_found=1,
                            ep_cov_r=0.,ep_nf_r=0.)
            self.assertEqual(r["shaping"],0.)
            outputs.append((h.snapshot(),r))
            legacy.append(StepGoal(hidden,100.,True).shaping(np.array([20.,0.])))
        self.assertNotEqual(*legacy)
        self.assertEqual(*outputs)

    def test_order_and_history(self):
        a,b=RadioHistory(),RadioHistory()
        for i in range(6):
            events=[Reply(5,-50.-i,4.),Reply(0,-55.,2.)]
            a.complete(i,(i,i),events)
            b.complete(i,(i,i),reversed(events))
        self.assertEqual(a.snapshot(),b.snapshot())
        x,d=a.observe(6)
        self.assertEqual(x.shape,(20,4,5))
        self.assertEqual(list(x[5,:,3]),[1,2,3,4])
        self.assertEqual(list(x[5,:,0]),[-55,-54,-53,-52])
        self.assertEqual(d[5],4)
        self.assertEqual(x[1].sum(),0)
        a.complete(7,(8,8),[])
        self.assertEqual(a.observe(7)[0][5,0,3],2.)
        b.complete(7,(8,8),[Reply(5,-60.,4.)])
        self.assertFalse(np.array_equal(a.observe(7)[0],b.observe(7)[0]))

    def test_invalid(self):
        h=RadioHistory()
        r=Reply(1,-60.,1.)
        h.complete(1,(0,0),[r])
        old=h.snapshot()
        for bad in ([r,r],[Reply(0,float('nan'),3.)],[Reply(1,-65.,4.)],
                    [Reply(20,-60.,1.)],[dict(node=1,xy=(0,0))]):
            with self.assertRaises((TypeError,ValueError)):
                h.complete(2,(1,0),bad)
            self.assertEqual(h.snapshot(),old)
        with self.assertRaises(ValueError):
            h.complete(.5,(0,0),[])
        with self.assertRaises(ValueError):
            h.observe(.5)
        with self.assertRaises(TypeError):
            public_reward(target=(1,1))

    def test_restore(self):
        h=RadioHistory()
        h.complete(4,(20,0),[Reply(2,-55.,2.)])
        t=RadioHistory.restore(json.loads(json.dumps(h.snapshot())))
        for a in [t,h]:
            a.complete(5,(30,0),[Reply(2,-56.,2.)])
        self.assertEqual(h.snapshot(),t.snapshot())
        corrupt=t.snapshot()
        corrupt["history"][2][0]["time_s"]=9
        with self.assertRaises(ValueError):
            RadioHistory.restore(corrupt)
        with self.assertRaises(ValueError):
            RadioHistory.restore(dict(t.snapshot(),map_seed=21000))
        h.reset()
        self.assertEqual(h.observe(0)[0].sum(),0)
