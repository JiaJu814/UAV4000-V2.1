import unittest
import numpy as np
from uav92.config import RADII
from uav92.geometry import hits
from uav92.uav_env import UAVEnv

TARGETS = ([(x, 0) for x in range(1, 9)] +
           [(8, y) for y in range(1, 9)] +
           [(x, 8) for x in range(7, 3, -1)])

class TestEpisode(unittest.TestCase):
    def test_trace_matches_episode(self):
        import csv
        import tempfile
        from pathlib import Path
        from uav92.baselines import Greedy
        from uav92.display import Tracks
        from uav92.evaluate import evaluate

        with tempfile.TemporaryDirectory() as directory:
            trace = Tracks(Path(directory), [8000], "Greedy", 0)
            maps = [TARGETS]
            stats = evaluate(Greedy(), maps, trace=trace)
            self.assertEqual(stats, evaluate(Greedy(), maps))
            self.assertTrue((trace.root / "map_8000.png").stat().st_size > 1000)
            with (trace.root / "map_8000.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), stats["total_steps"] + 1)
            self.assertEqual((rows[0]["x"], rows[-1]["x"], rows[-1]["y"]), ("0","0","0"))
            self.assertEqual(stats["collected_nodes"], 20)
            self.assertLessEqual(max(float(r["x_m"]) for r in rows), 400)
            self.assertLessEqual(max(float(r["y_m"]) for r in rows), 400)
            self.assertAlmostEqual(float(rows[-1]["battery_pct"]), stats["battery_remaining_pct"])

    def test_radius_coverage(self):
        self.assertEqual(RADII, (0, 50, 75, 100))
        grid = np.array([(x, y) for x in range(5) for y in range(5)])
        for pos, counts in [((2, 2), [1, 5, 9, 13]), ((0, 0), [1, 3, 4, 6])]:
            self.assertEqual([len(hits(pos, grid, np.ones(25), r)) for r in RADII], counts)

    def test_multi_collection(self):
        targets = [(1, 0), (2, 0), (2, 1), (3, 0)] + [(x, y) for y in (6, 7) for x in range(8)]
        for radius, count in zip(RADII, (1, 2, 3, 4)):
            env = UAVEnv(radius=radius)
            _, initial = env.reset(targets=targets)
            self.assertEqual(initial["collected_nodes"], 0)
            info = env.step(0)[-1]
            self.assertEqual(info["collected_nodes"], count)
            self.assertEqual(info["reward_terms"]["collect"], 20 * count)
            self.assertAlmostEqual(info["collect_energy_J"], count * env.spec.collection_energy_j)
            env.step(2)
            self.assertEqual(env.step(0)[-1]["collected_nodes"], count)

    def test_episode(self):
        for name, radius, expected in [
            (model, r, balance)
            for model, balance in [('DJI M4E', 262051.1788), ('DJI M3E', 200351.8157)]
            for r in RADII
        ]:
            env = UAVEnv(name, radius)
            obs, info = env.reset(targets=TARGETS)
            for action in [0]*8 + [3]*8 + [2]*8 + [1]*8:
                obs, reward, term, trunc, info = env.step(action)
            self.assertTrue(term and not trunc and info["success"])
            self.assertEqual((info["steps"],info["collected_nodes"]), (32,20))
            self.assertAlmostEqual(info["energy_rem_J"], expected, places=4)
            self.assertAlmostEqual(sum(info[k] for k in info if k.endswith("_energy_J")), env.spec.task_available_energy_j - expected, places=4)
