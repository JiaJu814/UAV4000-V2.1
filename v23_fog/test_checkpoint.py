from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .checkpoint import save,restore,snapshot,identity,cp
from .public import PublicEnv
from .audit_restore import equal


class Recovery(unittest.TestCase):
    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder=Path(root.name)
        self.a=PublicEnv()
        self.a.reset(seed=21000)
        self.job=identity(self.a._plant)

    def test_previous(self):
        first=snapshot(self.a)
        save(self.folder,self.a)
        self.a.step([.5,.5])
        save(self.folder,self.a).write_bytes(b"interrupted")
        b,_,name=restore(self.folder,seed=21000)
        self.assertEqual(name,"previous.pt")
        self.assertTrue(equal(snapshot(b),first))

    def test_job(self):
        save(self.folder,self.a)
        for seed,sigma in ((21001,0),(21000,2)):
            with self.assertRaises(cp.Incompatible):
                restore(self.folder,seed=seed,sigma=sigma)

    def test_foreign(self):
        for change in (dict(schema="D03"),dict(config={}),dict(hashes=())):
            with TemporaryDirectory() as folder:
                cp.save(folder,self.job|change,snapshot(self.a))
                with self.assertRaises(cp.Incompatible):
                    restore(folder,seed=21000)

    def test_invalid(self):
        for mutate in (lambda s:s.pop("noise"),lambda s:s["fields"].pop("steps"),
                       lambda s:s["poll"].update(q_start=None),
                       lambda s:s["coverage"].fill(255),lambda s:s["ack"].fill(1)):
            state=snapshot(self.a)
            mutate(state)
            cp.save(self.folder,self.job,state)
            with self.assertRaises(ValueError):
                restore(self.folder,seed=21000)
