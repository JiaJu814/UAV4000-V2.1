from pathlib import Path
import csv
import math
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from v22_fog import replay_checkpoint as cp
from v22_fog.maps import MapRegistry, TrainingPool
from .c1rl import Control, DOC, Policy, inputs, update
from .c1rl_eval import DIFFS, MEANS, summarize
from .c1rl_train import Job, budget, verify
from .feedback import public_reward
from .precheck137 import sweep
from .public import Observation
from .test_precheck139 import probe


class C1RL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.path = sweep()

    def ready(self):
        c = Control(self.path)
        c.leg, c.j = 2, 40
        x = np.array([*self.path[2][40], 16.8, 0, 210000, 100, 1, 20, 0, 0, 0], np.float32)
        return c, Observation(x, np.zeros((20, 4, 5), np.float32),
                              np.zeros((20, 2), np.float32), np.zeros((40, 40), np.uint8))

    def test_partitions(self):
        verify()
        pool = TrainingPool(42)
        self.assertEqual(set(pool.perm), set(range(100000, 110000)))
        with (DOC/"reference.csv").open() as f:
            refs = list(csv.DictReader(f))
        self.assertEqual([int(r["seed"]) for r in refs], list(range(23000, 23050)))
        registry = MapRegistry()
        for r in refs:
            seed = int(r["seed"])
            registry.load(seed, "dev")
            self.assertEqual(registry.manifest[seed].combined, r["map_hash"])
        for args in (("cpu", 24000, 16), ("cuda", 12000, 16), ("cpu", 65, 1)):
            with self.assertRaises(ValueError):
                budget(*args)

    def test_speed_and_public_completion(self):
        for z, speed in ((-100, 15.5), (0, 16.25), (100, 17)):
            c, f = self.ready()
            f.service[:] = 3  # all float32 demand and ACK pairs match
            u, mode = c.decide(f, z)
            self.assertEqual((mode, c.j, c.altered, c.home), ("rl", 40, True, None))
            np.testing.assert_allclose(u*20, [speed, 0])

    def test_takeover(self):
        c, f = self.ready()
        f.own[5] = 250
        self.assertEqual(c.decide(f, 0)[1], "scan")
        for n, mode in ((2, "slow"), (5, "brake")):
            c, f = self.ready()
            f.service[:n, 0] = 5
            f.service[0, 1] = 1
            self.assertEqual(c.decide(f, 0)[1], mode)
        c, f = self.ready()
        c.leg, c.j = 9, c.ends[-2]
        f.own[:4] = [150, 3500, 0, 0]
        u, mode = c.decide(f, 0)
        self.assertEqual(mode, "scan")
        np.testing.assert_array_equal(u, self.path[1][c.ends[-2]])

    def test_old_cursor_and_wait_regression(self):
        self.assertEqual(probe(self.path, "C3", "NE4", 40)["mode"], "slow")
        self.assertEqual(probe(self.path, "C3", "NE4", 39)["mode"], "brake")
        row = probe(self.path, "C3", "R4")
        self.assertEqual(row["j0"], row["j1"])

    def test_no_radio_or_distance(self):
        c, f = self.ready()
        f.service[0] = [4, 2]
        f.radio[0, 0, 4] = 1
        c.last[0] = 1
        x = inputs([f], [c], "cpu")
        f.radio[0, 0, :4] = [80, 4000, 97, 310]
        for a, b in zip(x, inputs([f], [c], "cpu"), strict=True):
            self.assertTrue(torch.equal(a, b))
        np.testing.assert_allclose(x[-1][0], [.02, .4, .05, 1-100/1500])
        r = public_reward(k_done=1, step_energy_j=300, hit_wall=False, terminal=0,
                          dt_rx_s=1, query_completed=False, new_cells=0, new_found=0,
                          ep_cov_r=0, ep_nf_r=0)
        self.assertEqual(r["shaping"], 0)
        self.assertAlmostEqual(r["r_train"], .1*(20-.3)+1.2-.2)

    def test_finite_update_and_mask(self):
        torch.manual_seed(42)
        c, f = self.ready()
        x = inputs([f]*8, [c]*8, "cpu")
        for active in (True, False):
            model = Policy()
            opt = torch.optim.Adam(model.parameters(), lr=.0003)
            z, lp, v = model.act(x, sample=True)
            flags = torch.zeros(8, dtype=torch.bool)
            row = (*x, z, lp, v, torch.arange(8).float(), flags, flags, ~flags if active else flags)
            stats = update(model, opt, [row], v, 4)
            self.assertEqual(stats["mean_head_delta"] > 0, active)
            self.assertTrue(math.isfinite(stats["loss"]) and 0 < stats["grad_norm"] < math.inf)
            with self.assertRaises(ValueError):
                update(model, opt, [row], torch.full_like(v, float("nan")), 4)

    def test_zero_wins(self):
        rows = [dict.fromkeys((*MEANS, *DIFFS), 0) | dict(seed=i, win=0, full=0,
                failure="not_found_all") for i in range(23000, 23050)]
        s = summarize(rows)
        self.assertEqual((s["n"], s["win"], s["not_found_all"], s["delta_C3_s"]), (50, 0, 50, None))
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_next_tick_restored(self):
        torch.manual_seed(42)
        job = Job("cpu", 1, self.path)
        job.reset([0])
        job.tick()
        with TemporaryDirectory() as out:
            key = dict(id="E140-test")
            cp.save(out, key, job.state())
            expected = job.tick()[0]
            restored = Job("cpu", 1, self.path)
            restored.restore(cp.read_file(Path(out)/"resume.pt", key))
            actual = restored.tick()[0]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True)))
        self.assertEqual(job.pool.global_ep_idx, restored.pool.global_ep_idx)
