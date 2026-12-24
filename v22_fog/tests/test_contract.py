import json
import unittest
from unittest.mock import patch

import numpy as np

from uav_cont import config as legacy, UAVContEnv
from uav_cont.maps import make_map
from v22_fog import FogConfig, FogEnv
from v22_fog.config import FIRST_ARMS
from v22_fog.maps import MapRegistry, TrainingPool, map_hashes, seed_range


class ContractTests(unittest.TestCase):
    def test_config_types_and_missing_keys(self):
        cfg = FogConfig("zero", np.int64(600), rx_w=1, query_w=np.float32(.5))
        self.assertEqual(FogConfig.from_json(cfg.to_json()), cfg)
        for field in ("radius_m", "rx_w", "query_w"):
            self.assertIs(type(getattr(cfg, field)), float)
            with self.assertRaises(ValueError):
                FogConfig("zero", **{field: True})
        for h in (True, 600., 700):
            with self.assertRaises(ValueError):
                FogConfig("zero", horizon=h)
        for data in ("{}", "null", "[]"):
            with self.assertRaises(ValueError):
                FogConfig.from_json(data)

    def test_frozen_config_and_old_dimensions(self):
        self.assertEqual(FIRST_ARMS, ("bilinear", "gaussian", "radius_mask"))
        for mode in FIRST_ARMS + ("zero",):
            cfg = FogConfig(mode=mode)
            self.assertEqual(FogConfig.from_json(cfg.to_json()), cfg)
            self.assertEqual(json.loads(cfg.to_json())["mode"], mode)
            env = FogEnv(cfg)
            env.reset(seed=100000)
            self.assertEqual(env.obs_dim, 85)
        self.assertEqual((legacy.OBS_DIM, UAVContEnv.obs_dim), (68, 68))
        self.assertEqual(legacy.RADII, (10., 50., 75., 100.))
        with self.assertRaises(TypeError):
            FogConfig()
        with self.assertRaises(ValueError):
            FogConfig(mode="one_hot")
        with self.assertRaises(ValueError):
            FogConfig(mode="zero", radius_m=40)

    def test_seal_before_generation_and_split_membership(self):
        self.assertEqual(seed_range("diagnostic"), range(21000, 21050))
        self.assertEqual(seed_range("dev"), range(23000, 23050))
        self.assertEqual(seed_range("train"), range(100000, 110000))
        registry = MapRegistry()
        self.assertEqual(seed_range("test"), range(26000, 26100))
        with patch("v22_fog.maps._make_map") as generate:
            for split in ("diagnostic", "train", "dev", "test"):
                for seed in (26000, 26099):
                    with self.assertRaises(PermissionError):
                        registry.load(seed, split)
            for seed in (0, 1000, 2001, 3000, 9107, 18099, 21000, 23049, 110000):
                with self.assertRaises(ValueError):
                    registry.load(seed, "train")
            with self.assertRaises(PermissionError):
                FogEnv(FogConfig(mode="zero")).reset(seed=26001)
            generate.assert_not_called()

    def test_hashes_reproducibility_and_conflicts(self):
        registry = MapRegistry()
        xy, seconds = registry.load(23000, "dev")
        np.testing.assert_array_equal(xy, make_map(23000))
        np.testing.assert_array_equal(seconds, np.random.default_rng([23000, 210]).uniform(2, 5, 20))
        hashes = map_hashes(xy, seconds)
        self.assertEqual(hashes, map_hashes(*registry.load(23000, "dev")))
        self.assertEqual(len(set(hashes)), 3)
        for i in (0, 1):
            args = [xy.copy(), seconds.copy()]
            args[i].flat[0] = 100. if i == 0 else 3.
            other = map_hashes(*args)
            self.assertNotEqual(hashes[i], other[i])
            self.assertNotEqual(hashes[2], other[2])
            self.assertEqual(hashes[1-i], other[1-i])
            with self.assertRaises(ValueError):
                registry.check(23000, *args)
            with self.assertRaises(ValueError):
                registry.check(21000, *args)
        with self.assertRaises(ValueError):
            map_hashes(xy, seconds * np.nan)
        with self.assertRaises(ValueError):
            map_hashes(xy + 4001., seconds)

    def test_global_order_exposure_and_wraparound(self):
        pool = TrainingPool(42)
        expected = np.random.default_rng([42, 2200]).permutation(range(100000, 110000))
        first = pool.assign([5, 0, 3])
        self.assertEqual(first, dict(zip([0, 3, 5], expected[:3])))
        self.assertEqual(pool.assign([7])[7], expected[3])
        self.assertEqual(pool.global_ep_idx, 4)
        with self.assertRaises(ValueError):
            pool.assign([0, 0])
        for _ in range(9996):
            pool.assign([0])
        self.assertEqual(pool.assign([1])[1], first[0])
        self.assertEqual(pool.exposure[first[0]], 2)
        self.assertEqual(sum(pool.exposure.values()), 10001)
