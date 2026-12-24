import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from uav_cont import config, uav_env
from uav_cont.agents import networks as old_net
from v22_fog import Actor, FogConfig, FogEnv, Job
from v22_fog.baseline_scan import ScanPolicy, baseline, sweep_order, waypoints
from v22_fog.e01_recheck import (LegacyActor, MAP_IDS, archived_actors, gae_check,
                                 members, parse_actor, rotate)
from v22_fog.evaluate import independent_test, validate
from v22_fog.maps import MapRegistry, TrainingPool, map_hashes, seed_range
from v22_fog.metrics import paired_maps, seed_summary
from v22_fog.networks import weight_hash
from v22_fog.observation import VisibleNodes
from v22_fog.polling import PollingState
from v22_fog import replay_checkpoint as cp

CFG = FogConfig("bilinear")


def visible(xy=(), left=(), found=0):
    return VisibleNodes(np.arange(len(left)), np.array(xy, float).reshape(-1, 2),
                        np.array(left, float), found)


class ScanTests(unittest.TestCase):
    def test_two_opt_can_change_first_stop(self):
        # Closest is x=900, but taking it last saves 200 m on return.
        nodes = visible([[900, 0], [1200, 0]], [3., 3.], 20)
        self.assertEqual(sweep_order([1000, 0], nodes), [1, 0])
        self.assertEqual(sweep_order([1000, 0], visible()), [])

    def test_only_visible_inputs_and_priorities(self):
        p = ScanPolicy(600)
        np.testing.assert_array_equal(waypoints(600)[:4], [[200, 500], [3800, 500],
                                                            [3800, 1500], [200, 1500]])
        self.assertEqual(waypoints(800)[-1].tolist(), [3700, 3350])
        pos, vel = np.array([800., 0.]), np.array([18., 0.])
        self.assertAlmostEqual(np.linalg.norm(p.act(pos, vel, visible())), .9)
        near = visible([[210, 0]], [2.], 1)
        self.assertLess(p.act(pos, vel, near)[0], 0.)
        self.assertEqual(p.state, "DWELL_FINISH")
        action = p.act(pos, vel, visible(found=1))
        self.assertEqual((p.state, p.index), ("SCAN", 0))
        self.assertAlmostEqual(np.linalg.norm(action), .9)
        p.act(pos, vel, visible([[210, 0]], [2.], 20))
        self.assertEqual(p.state, "SWEEP_REMAINING")
        action = p.act(np.array([10., 0.]), vel, visible(found=20))
        self.assertEqual(p.state, "RETURN_BASE")
        self.assertAlmostEqual(action[0], -(np.sqrt(65.)-5.)/20.)

    def test_shadow_catches_up_and_single_circle_disagreement(self):
        xy = np.full((20, 2), 3900.)
        xy[:3] = [[1605, 0], [405, 0], [1000, 0]]
        env = FogEnv(CFG, audit=True, geometry_audit=True)
        with patch.object(MapRegistry, "load", return_value=(xy, np.full(20, 2.))):
            env.reset(seed=100000)
        env.pos[:] = [1000., 0.]
        env.vel[:] = [20., 0.]
        env.poll = PollingState(1000., 1100., .5, env.pos.copy())
        env.discovered[2] = True
        env.stats.shadow[2] = env.left_s[2] = 2.
        _, _, _, _, info = env.step([1., 0.])
        row = env.stats.finish(info)
        self.assertAlmostEqual(row["query_overlap_eligible_s"], .5)
        self.assertAlmostEqual(row["rx_loss_same_path_s"], 0.)
        self.assertEqual(info["new_found"], 0)
        for key in ("B_start", "C_end"):
            self.assertEqual(row["geometry"][key]["extra_hits"], 1)
        self.assertNotIn("geometry", info)


class EvaluationTests(unittest.TestCase):
    def test_active_variance_and_fixed_shuffle_donors(self):
        actor = Actor(CFG, "PPO")
        reset = FogEnv.reset

        def short(env, *, seed):
            first = reset(env, seed=seed)
            env.steps = 599 if seed == 23000 else 598
            return first

        with patch.object(FogEnv, "reset", short), patch.object(
                type(actor.encoder), "activation_variance",
                side_effect=lambda vec, cov: [len(vec), len(cov)]) as measure:
            normal = validate(actor, [23000, 23001])
            shuffle = validate(actor, [23000, 23001], intervention="shuffle")
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(normal["conv1_variance"], [5/3, 5/3])
        self.assertEqual(shuffle["metrics"]["n"], 2)

    def test_frozen_actor_and_each_cross_split_hash(self):
        # Synthetic coordinates AND demands. Never instantiate sealed map data in tests.
        actor, identity = Actor(CFG, "PPO"), Job(CFG).identity()
        reset, rng = FogEnv.reset, np.random.default_rng

        def short(env, *, seed):
            first = reset(env, seed=seed)
            env.steps = 599
            return first

        def xy(seed):
            return rng(seed + 500000).uniform(200, 3500, (20, 2))

        with TemporaryDirectory() as root, patch.object(FogEnv, "reset", short), \
                patch("v22_fog.evaluate.make_map", side_effect=xy), \
                patch("v22_fog.evaluate.np.random.default_rng",
                      side_effect=lambda key: rng(key[0] + 600000)):
            folder = Path(root)
            config, manifest = folder / "config.json", folder / "manifest.json"
            config.write_bytes(CFG.to_json().encode())
            manifest.write_bytes(json.dumps(dict(identity=identity,
                                      seeds=list(seed_range("test")))).encode())
            known = {m: tuple(map_hashes(xy(m), rng(m).uniform(2, 5, 20)))
                     for m in (100000, 23000)}

            def evaluate(hashes):
                packet = dict(steps=160000, actor=actor.state_dict(),
                              actor_sha256=weight_hash(actor), map_hashes=hashes)
                weights = cp.save(folder, identity, packet, "final.pt")
                def digest(path):
                    return hashlib.sha256(path.read_bytes()).hexdigest()
                return independent_test(config, weights, manifest, config_sha256=digest(config),
                                        weights_sha256=digest(weights),
                                        manifest_sha256=digest(manifest))

            result = evaluate(known)
            self.assertEqual(result["metrics"]["n"], 100)
            self.assertEqual(result["actor_sha256"], weight_hash(actor))
            self.assertEqual([r["map_seed"] for r in result["rows"]], list(seed_range("test")))
            for i, field in enumerate(("coordinates", "demands", "combined")):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "collision"):
                    changed = list(known[23000])
                    changed[i] = result["rows"][0]["map_hashes"][field]
                    evaluate({**known, 23000: tuple(changed)})

    def test_sealed_before_generation(self):
        pool = TrainingPool(42)
        pool.perm[0] = 26000
        with patch("v22_fog.maps._make_map") as make, patch("v22_fog.evaluate.make_map") as sealed:
            with self.assertRaises(PermissionError):
                pool.assign([0])
            with self.assertRaises(PermissionError):
                validate(Actor(CFG, "PPO"), [23000, 26099])
            with self.assertRaises(PermissionError):
                baseline(CFG, split="test")
            with TemporaryDirectory() as folder:
                path = Path(folder) / "artifact"
                path.write_text(CFG.to_json(), encoding="utf8")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                for key in ("config_sha256", "weights_sha256", "manifest_sha256"):
                    hashes = dict(config_sha256=digest, weights_sha256=digest, manifest_sha256=digest)
                    hashes[key] = "0"*64
                    with self.assertRaises(PermissionError):
                        independent_test(path, path, path, **hashes)
            make.assert_not_called()
            sealed.assert_not_called()

    def test_validate_frozen_rng_and_pairing(self):
        actor = Actor(CFG, "PPO").train()
        cpu = torch.get_rng_state()
        original = FogEnv.reset

        def short(env, *, seed):
            observation = original(env, seed=seed)
            env.steps = 598
            return observation

        with patch.object(FogEnv, "reset", short):
            normal = validate(actor, [23000, 23001])
            shuffle = validate(actor, [23000, 23001], intervention="shuffle")
        self.assertTrue(actor.training)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertEqual(normal["actor_sha256"], shuffle["actor_sha256"])
        self.assertEqual(normal["metrics"]["n"], 2)
        self.assertEqual([r["map_hashes"] for r in normal["rows"]],
                         [r["map_hashes"] for r in shuffle["rows"]])
        json.dumps(normal, allow_nan=False)
        paired = paired_maps(normal["rows"], shuffle["rows"][::-1])
        self.assertEqual(paired["counts"]["neither"], 2)
        self.assertEqual(seed_summary({i: normal["rows"] for i in (42, 43, 44)})["sd_win"], 0.)
        shuffle["rows"][0]["map_hashes"]["combined"] = "different"
        with self.assertRaises(ValueError):
            paired_maps(normal["rows"], shuffle["rows"])


class LegacyTests(unittest.TestCase):
    def test_job_whitelist_identity_actor_and_rotation(self):
        jobs = list(members())
        self.assertEqual(len(jobs) * len(MAP_IDS), 320)
        self.assertEqual(list(MAP_IDS), list(range(3000, 3020)))
        for name, job, step in jobs:
            self.assertNotIn("-pause", name)
            self.assertNotIn("-resume", name)
            self.assertEqual((job["radius_m"], job["drone"]), (40, "M3E"))
            self.assertEqual(step, 10000 if name.endswith("previous.pt") else 20000)
        for name, job, step in (jobs[0], jobs[-1]):
            actor = LegacyActor(job["algo"])
            state = dict(identity=job, steps=step, parts={"actor": actor.state_dict()})
            parsed = parse_actor(state, job, step)
            self.assertFalse(parsed.training)
            self.assertEqual(parsed.body[0].in_features, 76)
            with self.assertRaises(ValueError):
                parse_actor(state, job, step + 1)
            with self.assertRaises(ValueError):
                parse_actor(state, dict(job, seed=43), step)
        raw = np.zeros(68)
        raw[65] = 1
        np.testing.assert_allclose(rotate(raw, [1., 0.]), [0., 1.])
        self.assertEqual(old_net.OBS_DIM, 68)
        self.assertEqual(uav_env.RADII, config.RADII)

    def test_bad_hash_and_gae(self):
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.zip"
            bad.write_bytes(b"wrong archive")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                next(archived_actors(bad))
        report = gae_check()
        self.assertEqual(set(report), {125, 250, 2000})
        for row in report.values():
            self.assertLess(max(row["implementation_max_abs"].values()), 1e-6)
        self.assertEqual(report[2000]["cut_max_abs"], 0)
        self.assertGreater(report[125]["cut_max_abs"], 0)
