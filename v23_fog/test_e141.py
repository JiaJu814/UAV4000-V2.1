import unittest

import numpy as np
from .e141 import Release, parameters
from .e141_maps import OPEN, RESERVED, Registry, cluster, prepare
from .e141_run import d04, path, run
from .e141_stats import classify, oracle
from .public import Observation


def frame(step, ack, speed=0, fresh=False):
    own = np.array([1600,500,speed,0,200000,step*2.5,1,0,0,0,0],np.float32)
    service = np.zeros((20,2),np.float32)
    service[:6,0] = 5
    service[0,1] = ack
    if fresh:
        service[6:10,0] = 5
    radio = np.zeros((20,4,5),np.float32)
    radio[0,:2,0] = [-74,-77]
    radio[0,:2,4] = 1
    return Observation(own,radio,service,np.zeros((40,40),np.uint8))


def controller(arm):
    c = Release(arm,path())
    c.leg, c.altered, c.pause = 2, True, True
    c.batch[:6] = [30,30,10,10,10,10]
    c.refresh[[10,30]] = [10,49]
    return c


class TestRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = {j[1]:j for j in prepare()}

    def test_a0_frames(self):
        for seed in (23000,137004,"CE4"):
            base = run(self.jobs[seed],"C3")
            other = run(self.jobs[seed],"A0")
            self.assertEqual(base[1],other[1])
            self.assertTrue(other[0]["historical_match"])
        self.assertEqual(parameters("A0"),(5,"backlog",False))

    def test_vertical(self):
        for seed in (137004,137019):
            row,_,snap = run(self.jobs[seed],"A1")
            self.assertIn(row["segment"],(3,5,7))
            self.assertGreater(sum(snap["S0"]["delta_ack"]),0)

    def test_heavy_and_dead_debt(self):
        for arm,expected in (("A0","hold"),("B1","hold"),("H0","hold"),("A1","track"),("H1","track")):
            self.assertEqual(controller(arm).step(frame(50,1))[1],expected)
        self.assertEqual(controller("H0").step(frame(50,5))[1],"track")

    def test_guard(self):
        for arm,fresh,expected in (("A4",False,"track"),("H4",False,"brake"),("A4",True,"brake")):
            c = controller(arm)
            c.batch[:6] = 30
            self.assertEqual(c.step(frame(50,1))[1],"track")
            self.assertEqual(c.step(frame(51,2,5,fresh))[1],expected)
            self.assertEqual(c.stops,int(expected=="brake"))
            self.assertEqual(c.pause,expected=="brake")
        c = controller("A1")
        c.step(frame(50,1))
        self.assertEqual(c.step(frame(51,2,5))[1],"track")

    def test_wait_and_safety(self):
        for name in ("waits","energy","ack"):
            c = controller("A4")
            f = frame(50,1)
            if name=="waits":
                c.waits=40
            if name=="energy":
                f.own[4]=100
            if name=="ack":
                c.last[0]=1
            c.step(f)
            self.assertIsNone(c.decision)
        c = controller("A1")
        c.step(frame(50,1))
        c.pause=True
        self.assertEqual(c.step(frame(51,2))[1],"hold")
        self.assertEqual(c.decision,50)

    def test_public_features(self):
        c = controller("A0")
        c.last[0] = .25
        c.step(frame(50,1))
        s = c.snapshot
        self.assertEqual(set(s),{"S0","S1","R"})
        keys = {"own","service","delta_ack"}
        self.assertEqual(set(s["S0"]),keys)
        self.assertEqual(set(s["S1"]),keys|{"radio"})
        self.assertEqual(set(s["R"]),keys|{"radio","delta_dbm"})
        self.assertEqual(s["S0"]["delta_ack"][0],.75)
        self.assertFalse(np.array(s["S1"]["radio"])[:,:,0].any())
        self.assertEqual(s["R"]["delta_dbm"][0][0],3)

    def test_partitions(self):
        reg = Registry()
        ids = set(OPEN["new"])
        self.assertEqual(len(ids.union(*RESERVED)),400)
        self.assertTrue(ids.union(*RESERVED).isdisjoint(range(26000,26100)))
        for r in RESERVED:
            with self.assertRaises(PermissionError):
                cluster(r.start)
        with self.assertRaises(PermissionError):
            cluster(137000)
        for seed in ids:
            x,y = reg.load(seed,"new")
            np.testing.assert_array_equal(x,self.jobs[seed][2])
            np.testing.assert_array_equal(y,self.jobs[seed][3])
        with self.assertRaises(ValueError):
            reg.check(141000,x+0.01,y)
        self.assertEqual(len({j[4].combined for j in self.jobs.values()}),138)

    def test_return(self):
        row,trace,_ = run(self.jobs[137019],"A4")
        self.assertAlmostEqual(d04(row),sum(t[9] for t in trace),9)
        self.assertAlmostEqual(d04(dict(win=0,done=0,step_cost_J=0,walls=0,rx_s=0,
                                        steps=600,coverage_pct=0,found=0)),-130)

    def test_oracle(self):
        arms = ("A0","A1","A2")
        def group(a,b,c):
            return {k:dict(win=int(v is not None),violations=0,return_d04=v if v is not None else 100)
                    for k,v in zip(("C3",*arms),(a,a,b,c))}
        g = [group(1,0,None)]*4+[group(0,1,1.1)]*4+[group(0,0,0)]*32
        r = oracle(g,arms)
        self.assertEqual((r["effective"],r["diverse"],r["fixed"]),(8,2,"A0"))
        self.assertAlmostEqual(r["gain"],.11)
        self.assertEqual(classify(g[-1],arms)["unique"],"")
        self.assertEqual(classify(group(0,.2,0),arms)["effective"],1)
        self.assertEqual(oracle(g[4:],arms)["fixed"],"A2")
        self.assertEqual(oracle([group(None,1,1)],arms)["rescues"],1)
