import unittest

import numpy as np
import torch

from uav_cont.config import get_spec
from uav_cont.energy import return_cost
from v22_fog.config import FogConfig, OBS_DIM
from v22_fog.coverage import aggregate, update_coverage
from v22_fog.observation import encode, visible_nodes, mlp_input
from v22_fog.polling import PollingState
from v22_fog.position_encoding import cnn_input


class VectorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = FogConfig(mode="bilinear")
        self.q = np.array([100., 200.])
        self.vel = np.array([0., 10.])
        self.spec = get_spec(self.cfg.drone)
        self.xy = np.full((20, 2), 101.)
        self.left = np.full(20, 2.)
        self.known = np.zeros(20, dtype=bool)
        self.poll = PollingState(distance_m=354., next_trigger_m=400.,
                                 query_rem_s=.3, q_start=np.array([98., 197.]))

    def vector(self):
        nodes = visible_nodes(self.q, self.known, self.xy, self.left)
        return encode(self.cfg, self.q, self.vel, self.spec.task_available_energy_j/2,
                      self.spec, 150, nodes, self.poll)

    def test_all_85_slots_and_one_forward_scale(self):
        self.xy[[1, 3, 4]] = [[100, 300], [130, 240], [60, 230]]
        self.known[[1, 3, 4, 9]] = True
        self.left[[1, 3, 4, 9]] = [4., 1., 3., 0.]
        vec = self.vector()
        self.assertEqual((vec.shape, vec.dtype), ((85,), np.float32))
        expected = np.zeros(85, np.float32)
        expected[:4] = [.025, .05, .5, return_cost(self.spec, self.q)
                        / self.spec.task_available_energy_j]
        expected[4:10] = np.array([30, 40, -40, 30, 0, 100]) / 4000
        expected[44:47] = [.2, .6, .8]
        expected[64:76] = [.6, .8, 0, .5, .3, .4, .5, 1., .4, .3, .75, 600/650]
        expected[76:] = [.2, .05, .46, .6, 0, 1, 0, -.2, -.3]
        np.testing.assert_allclose(vec, expected)
        raw = torch.from_numpy(vec).unsqueeze(0)
        out = mlp_input(raw)
        np.testing.assert_allclose(vec, expected)
        expected[4:64] /= np.sqrt(20.)
        np.testing.assert_allclose(out[0].numpy(), expected, rtol=2e-7)

    def test_explore_return_zero_distance(self):
        vec = self.vector()
        self.assertFalse(vec[4:66].any() or vec[68:74].any() or vec[75])
        np.testing.assert_array_equal(vec[80:83], [1, 0, 0])
        self.known[:] = True
        self.left[:] = 0.
        self.poll = PollingState(next_trigger_m=np.inf, query_rem_s=0., q_start=None)
        vec = self.vector()
        np.testing.assert_array_equal(vec[78:85], [0, 0, 0, 0, 1, 0, 0])
        self.assertAlmostEqual(vec[75], 20/(20 + np.linalg.norm(self.q)))
        np.testing.assert_allclose(vec[64:66], -self.q / np.linalg.norm(self.q))
        self.q[:] = 0.
        vec = self.vector()
        self.assertFalse(vec[64:66].any())
        np.testing.assert_array_equal(vec[[70, 71, 75]], [1., 1., 1.])


class PositionTests(unittest.TestCase):
    def test_intersection_coverage_and_idempotence(self):
        cov = np.zeros((400, 400), bool)
        a, b = (1000., 1000.), (1010., 1000.)
        n = update_coverage(cov, a, b, 600.)
        y, x = np.mgrid[5:4000:10, 5:4000:10]
        expected = ((x-1000)**2 + (y-1000)**2 <= 600**2) & (
                    (x-1010)**2 + (y-1000)**2 <= 600**2)
        np.testing.assert_array_equal(cov, expected)
        self.assertEqual(n, expected.sum())
        self.assertEqual(update_coverage(cov, b, a, 600.), 0)
        cells = aggregate(cov)
        self.assertEqual((cells.shape, cells.dtype), ((40, 40), np.uint8))
        self.assertEqual(cells.max(), 100)
        self.assertEqual(cells.sum(), n)

    def test_channels_centroids_boundaries_and_devices(self):
        fine = np.zeros((400, 400), bool)
        q = (3500., 500.)
        # Symmetric footprint for centroid test. A 600 m disc here clips two edges.
        update_coverage(fine, q, q, 400.)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            vec = torch.zeros((4, OBS_DIM), device=device)
            vec[:, :2] = torch.tensor([q, [0., 0.], [4000., 4000.], [50., 50.]],
                                      device=device) / 4000
            cov = torch.zeros((4, 40, 40), dtype=torch.uint8, device=device)
            cov[0] = torch.as_tensor(aggregate(fine), device=device)
            saved = cov.clone()
            centers = torch.arange(40, device=device) * 100. + 50.
            d2 = (centers[None, :] - 3500.)**2 + (centers[:, None] - 500.)**2
            for mode in ("zero", "bilinear", "gaussian", "radius_mask"):
                data = cnn_input(vec, cov, FogConfig(mode=mode))
                self.assertEqual((data.shape, data.device, data.dtype),
                                 ((4, 2, 40, 40), vec.device, torch.float32))
                torch.testing.assert_close(data[:, 0], saved.float()/100)
                torch.testing.assert_close(cov, saved)
                pos = data[:, 1]
                if mode == "zero":
                    self.assertFalse(pos.any())
                elif mode == "bilinear":
                    torch.testing.assert_close(pos.sum((1, 2)), torch.ones(4, device=device))
                    self.assertAlmostEqual(pos[1, 0, 0].detach().cpu().item(), 1., places=6)
                    self.assertAlmostEqual(pos[2, 39, 39].detach().cpu().item(), 1., places=6)
                    self.assertAlmostEqual(pos[0, 4, 34].detach().cpu().item(), .25, places=5)
                    for channel in data[0]:
                        xy = torch.stack([channel.sum(0), channel.sum(1)]) @ centers
                        torch.testing.assert_close(xy / channel.sum(), vec[0, :2] * 4000)
                elif mode == "gaussian":
                    torch.testing.assert_close(pos[0], torch.exp(-d2 / 80000))
                    self.assertAlmostEqual(pos[1, 0, 0].item(), np.exp(-5000/80000), 6)
                else:
                    torch.testing.assert_close(pos[0], (d2 <= 600**2).float())
                    self.assertEqual(pos[3, 0, 6].detach().cpu().item(), 1.)
                    self.assertEqual(pos[3, 0, 7].detach().cpu().item(), 0.)
                    wide = cnn_input(vec, cov, FogConfig(mode=mode, radius_m=800))
                    self.assertEqual(wide[3, 0, 0, 8].detach().cpu().item(), 0.)
                    self.assertEqual(wide[3, 1, 0, 8].detach().cpu().item(), 1.)
