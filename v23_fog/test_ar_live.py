import unittest
from .ar_live import make_job,resumable


class PlanTests(unittest.TestCase):
    def test_pause(self):
        entry=dict(attempt=1,steps=2016,checkpoint=2016,planned_session="a")
        state=dict(jobs={"j":entry},session="a",state="paused",experiment="V2.3-E37-independent")
        for exp in ("E37","E57","E65","E73","E83","E126"):
            case=dict(state,experiment=f"V2.3-{exp}-independent")
            self.assertTrue(resumable(case,"j",False))
            self.assertFalse(resumable(case,"j",True))
            self.assertFalse(resumable(dict(case,experiment=f"V2.3-{exp}-persistent"),"j",False))
        self.assertFalse(resumable(state,"j",True))
        for change in (dict(blocked=True),dict(checkpoint=2000),dict(attempt=2),
                       dict(planned_session="b"),dict(steps=2032)):
            self.assertFalse(resumable(dict(state,jobs={"j":entry|change}),"j",False))
        self.assertFalse(resumable(dict(state,experiment="V2.3-E37-persistent"),"j",False))

    def test_arm_identity(self):
        a=make_job("independent").identity()
        b=make_job("persistent").identity()
        self.assertEqual(a|dict(rho=.85),b)
        self.assertTrue(a["optimize"])
        self.assertEqual(a["budget"],12000)
