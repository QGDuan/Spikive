"""Small, deterministic checks of discrete input, local learning, and the saved network."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pulse import Network

HERE = Path(__file__).parent


def net(rows, threshold=0.18, decay=0.85):
    entries = [p for row in rows for p in row]
    return Network(
        np.cumsum([0] + [len(row) for row in rows], dtype=np.int32),
        np.array([d for d, w in entries], np.int32),
        np.array([w for d, w in entries], np.float64),
        np.full(len(rows), -threshold),
        decay,
    )


class TestPulse(unittest.TestCase):
    def test_sum_before_threshold(self):
        n = net([[(1, 0.5), (2, 0.5)], [(3, 0.10)], [(3, 0.11)], []])
        self.assertEqual(n.click(0)[0], [[0], [1, 2], [3]])
        self.assertEqual(n.click(1)[0], [[1]])
        self.assertEqual(n.click(2)[0], [[2]])
        n.W[2:] = [0.4, -0.3]
        self.assertEqual(n.click(0)[0], [[0], [1, 2]])
        n.dst[0:2] = [2, 1]
        self.assertEqual(n.click(0)[0], [[0], [2, 1]])

    def test_leak_after_missing_tick(self):
        n = net([[(1, 0.5), (3, 0.10)], [(2, 0.5)], [(3, 0.12)], []])
        waves, reads, state = n._run(0, 4)
        self.assertEqual(waves, [[0], [1], [2], [3]])
        self.assertAlmostEqual(state[3][1], 0.10 * 0.85**2 + 0.12)
        self.assertEqual(reads, 4)
        n.W[3] = 0.10
        self.assertEqual(n.click(0)[0], [[0], [1], [2]])

    def test_cycle_and_query_isolation(self):
        n = net([[(1, 0.6)], [(2, 0.7)], [(0, 0.8)]])
        self.assertEqual(n.click(0, None), ([[0], [1], [2]], 3))
        self.assertEqual(n.click(1, 1), ([[1], [2]], 1))
        self.assertEqual(n.click(0, 0), ([[0]], 0))
        self.assertEqual(n.click(0, None), ([[0], [1], [2]], 3))

    def test_local_update(self):
        n = net([[(1, 0.5), (3, 0.10)], [(2, 0.5)], [(3, 0.12)], [], [(0, 0.6)]])
        f = np.array([[1.0, 0.0]] * 5)
        f.setflags(write=False)
        w = n.W.copy()
        b = n.Bn.copy()
        n.observe(0, f)
        self.assertGreater(n.Bn[3], b[3])
        self.assertEqual(n.Bn[0], b[0])
        self.assertEqual(n.Bn[4], b[4])
        self.assertEqual(n.W[4], w[4])
        self.assertAlmostEqual((n.W[1] - w[1]) / (n.W[3] - w[3]), 0.85**2)
        n.observe(0, f, teacher=np.array([0.0, 1.0]))
        self.assertLess(n.Bn[3], b[3])
        self.assertTrue((n.Bn < 0).all())

    def test_state_roundtrip(self):
        n = net([[(1, 0.3)], []])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "small.npz"
            n.save(path)
            self.assertEqual(n.click(0), Network.load(path).click(0))

    def test_sample(self):
        n = Network.load(HERE / "s10u.npz")
        self.assertEqual(
            n.click(18343), ([[18343], [4088, 4197], [3418, 5838], [7774]], 72)
        )
        self.assertEqual(n.click(5838)[0], [[5838], [7774]])
        self.assertAlmostEqual(n._run(18343, 4)[2][5838][1], 0.1973404, places=6)

    def test_online_directions(self):
        import torch

        from gsn import GSN

        xyz = torch.eye(3)
        f = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]], requires_grad=True)
        m = GSN(xyz, f, [0, 0, 1], [1, 2, 2], [1.0, 1.0, 1.0])
        m.observe_directions([0])
        self.assertTrue((m.B[1:] == 0).all())
        self.assertGreater(m.logits(False)[0].item(), 0.0)
        self.assertIsNone(f.grad)
        self.assertTrue(torch.equal(f, m.f))
        m.observe_directions([2])
        self.assertLess(m.logits(False)[2].item(), 0.0)

    def test_pair_occlusion(self):
        from rays import pairs

        pix = np.array([1, 1, 1, 1, 2])
        ids = np.arange(5)
        for front in (0.1, 0.8):
            k, g = pairs(pix, ids, np.array([front, 0.6, 0.8, 0.5, 0.2]), 5)
            self.assertAlmostEqual(float(g[k == 1 * 5 + 3][0]), 0.06)
            self.assertNotIn(3 * 5 + 4, k)
            self.assertAlmostEqual(float(g[k == 1 * 5 + 2][0]), 0.48)


if __name__ == "__main__":
    unittest.main()
