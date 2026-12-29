import ast
import inspect
import unittest

import numpy as np
from v22_fog.config import FogConfig, WORLD
from v23_fog.public import PublicEnv
from . import d11
from .d11 import Frame, Packet, GridFilter, Pilot, expected, probabilities, strength_log
from .d11_env import Dual
from .d11_run import intersections, reward_sum, identities
from .d11_stats import node_metrics, paired


def scene(distance):
    e = Dual()
    xy = np.array([(distance,0)]+[(3800,3200)]*19,float)
    e._load_map = lambda seed: (xy,np.full(20,4.))
    e.reset(seed=23000)
    return e


class Tests(unittest.TestCase):
    def test_discover_service_boundaries(self):
        for distance, found, rx in ((600.01,0,0),(600,1,0),(450,1,0),(300.01,1,0),(300,1,2)):
            e = scene(distance)
            info = e.step((0,0))[-1]
            self.assertEqual((info["found_nodes"],e.rx_s,e.query_s),(found,rx,.5))
            self.assertEqual(info["shaping"],0)
            self.assertEqual(e.frame("B").service[0,1],rx)
            self.assertAlmostEqual(info["step_energy_j"]-info["step_flight_j"],.5*(rx+.5))

    def test_approach_and_resume(self):
        e = scene(450)
        for _ in range(10):
            e.step((.85,0))
            if e.pos[0]<150:
                self.assertEqual(e.ack[0],0)
        self.assertEqual(e.ack[0],4.)
        self.assertEqual(e.left_s[0],0.)

    def test_strength(self):
        self.assertEqual(expected(100.),-80.)
        self.assertAlmostEqual(strength_log(5.,5),-.5)
        self.assertAlmostEqual(strength_log(5.,0),-50.)
        for s in (0,5):
            vals = strength_log(np.arange(6),s)
            self.assertTrue(np.all(np.diff(vals)<0))
            self.assertEqual(vals[0],0)
        a = scene(100)
        a.step((0,0))
        self.assertEqual(a.frame("R0").packet.levels,(-80.,))
        self.assertAlmostEqual(a.frame("R5").packet.levels[0],-80+5*np.random.default_rng([23000,2302]).standard_normal(),places=4)

    def test_normalization_and_silence(self):
        a = GridFilter(None)
        q = Packet((25,25),(25,25),(0,),None)
        a.update(q)
        w = probabilities(a.logs[0])
        self.assertAlmostEqual(w.sum(),1.)
        self.assertGreater(w[0],w[-1])
        a.update(Packet((825,25),(825,25),(),None))
        w = probabilities(a.logs[0])
        self.assertGreater(w[0],w[10])
        self.assertAlmostEqual(w.sum(),1.)
        for sigma in (0,5):
            r = GridFilter(sigma)
            r.update(q._replace(levels=(-80.,)))
            p = probabilities(r.logs[0])
            self.assertGreater(p[2],p[4])
            self.assertAlmostEqual(p.sum(),1.)

    def test_channel_firewall(self):
        self.assertEqual(Frame._fields,("step","xy","service","packet"))
        self.assertEqual(Packet._fields,("start","end","ids","levels"))
        tree = ast.parse(inspect.getsource(d11))
        for node in ast.walk(tree):
            if isinstance(node,ast.Attribute):
                self.assertNotIn(node.attr,("_targets","left_s","_required_s","map_seed","_plant","poly","reward"))
            if isinstance(node,ast.ImportFrom):
                self.assertIn(node.module,("typing","pathlib"))
        a,b = scene(400),scene(550)
        for e in (a,b):
            e.step((0,0))
        self.assertNotEqual(a.frame("R0").packet.levels,b.frame("R0").packet.levels)
        self.assertIsNone(a.frame("B").packet.levels)
        x,y = Pilot("B"),Pilot("B")
        with self.assertRaises(ValueError):
            x.step(a.frame("R5"))
        np.testing.assert_array_equal(x.step(a.frame("B"))[0],y.step(b.frame("B"))[0])
        np.testing.assert_array_equal(x.grid.logs[0],y.grid.logs[0])
        with self.assertRaises(ValueError):
            x.step(a)

    def test_reproducible_public_actions(self):
        trace = []
        for _ in range(2):
            e = Dual()
            e.reset(seed=23000)
            policy = Pilot("R5")
            rows = []
            for j in range(20):
                f = e.frame("R5")
                u, mode, idx = policy.step(f)
                rows.append((tuple(u),mode,idx,f.packet))
                e.step(u)
            trace.append(rows)
        self.assertEqual(*trace)

    def test_defaults_and_allowlist(self):
        with self.assertRaises(PermissionError):
            Dual().reset(seed=22999)
        cfg = FogConfig("bilinear")
        self.assertEqual((cfg.radius_m,cfg.rx_w,cfg.query_w,WORLD.interval_m,WORLD.vmax),(600,.5,.5,100,20))
        self.assertEqual(PublicEnv()._plant.config,cfg)
        self.assertEqual(set(identities()),set(range(23000,23050)))

    def test_scoring(self):
        path = np.array([[0,0],[40,0]])
        self.assertEqual(intersections(path,np.array([[20,300],[20,301]])).tolist(),[True,False])
        fields = "delay enter_delay enter_J service_s error1 error2 error4 error_last entropy2 entropy_last hit_queries hit_steps"
        nodes = [dict.fromkeys(fields.split()) for _ in range(20)]
        nodes[0].update(delay=3,enter_delay=2)
        nodes[1].update(delay=50,enter_delay=1)
        metrics = node_metrics(nodes)
        self.assertEqual(metrics["L"],(19*40+3)/20)
        self.assertEqual(metrics["enter_delay_mean"],1.5)
        self.assertEqual(paired([1,2],[3,4])["ci_high"],-2)
        self.assertEqual(reward_sum(dict(done=0,step_J=0,walls=0,win=0,rx_s=0,steps=600,coverage_pct=0,found=0)),-130.)

    def test_p1_and_shared_decisions(self):
        for arm in ("B","R0","R2","R5","F","O"):
            ctrl = Pilot(arm)
            u,mode,_ = ctrl.step(Frame(50,(100.,100.),np.full((20,2),3,np.float32),None))
            self.assertEqual(mode,"scan")
            self.assertGreater(u[0],0)
            self.assertGreater(u[1],0)
