"""Unit tests for V2.2-E22 (E16 extended to 320k)."""
import unittest

from . import e16, e22


class E16ExtendedTests(unittest.TestCase):
    def test_freeze_and_single_factor_delta(self):
        spec = e22.frozen_config()
        e16_spec = e16.frozen_config()
        self.assertEqual(spec["experiment"], "V2.2-E22")
        self.assertEqual(spec["cfg"]["network"]["schedule"]["steps"], 320000)
        self.assertEqual(spec["cfg"]["network"]["checkpoints"], [40000, 80000, 160000, 240000, 320000])
        self.assertEqual(spec["gates"]["at"], 320000)
        self.assertEqual(spec["cfg"]["world"]["obs_dim"], e16_spec["cfg"]["world"]["obs_dim"])
        self.assertEqual(spec["cfg"]["network"]["schedule"]["gamma"], e16_spec["cfg"]["network"]["schedule"]["gamma"])
        self.assertEqual(spec["cfg"]["network"]["schedule"]["rollout_size"], e16_spec["cfg"]["network"]["schedule"]["rollout_size"])
        jobs, digest = e22.plan()
        self.assertEqual(list(jobs), [e22.KEY])
        self.assertEqual(len(digest), 64)
        self.assertNotEqual(jobs[e22.KEY].identity(), e16.plan()[0][e16.KEY].identity())


if __name__ == "__main__":
    unittest.main()
