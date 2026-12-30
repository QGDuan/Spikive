"""Mechanical tests, independent of DTU files."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dtu_scene import build, render
from observer import partition
from pulse import Network
from test_pulse import net


class CheckDTU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.fn = build(cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_occluded_center(self):
        # Two parallel surfels hit a single central pixel, with integrated weights .3 and .56.
        geom = (
            np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0]]),
            np.repeat(np.eye(3)[None, :, :2], 2, 0) * 0.01,
            np.array([0.8, 0.3]),
        )
        cam = ("a", 5, 5, np.array([3.0, 3.0, 2.5, 2.5]), np.eye(3), np.zeros(3))
        im, w, h = render(self.fn, geom, cam, 1)
        self.assertEqual(im[2, 2], 0)
        np.testing.assert_allclose(w[2, 2], 0.56)
        self.assertEqual(h["id"][h["pix"] == 12].tolist(), [1, 0])
        np.testing.assert_allclose(h["w"][h["pix"] == 12], [0.3, 0.56])

    def test_partial_clusters(self):
        x = net(
            [
                [(1, 0.5), (2, 0.5)],
                [(3, 0.095)],
                [(3, 0.098)],
                [(1, 0.28)],
                [],
                [(6, 0.3)],
                [(5, 0.29)],
            ]
        )
        labels, stats = partition(self.dir, x, 4)
        self.assertEqual(labels.tolist(), [0, 0, 0, 0, -1, 1, 1])
        self.assertEqual(stats["grouped_nodes"], 6)
        self.assertEqual(stats["unobserved"], 1)
        self.assertEqual(stats["nontrivial"], 2)

    def test_mechanism_does_not_imply_transitivity(self):
        # Endpoints separated by 60 degrees, neighbors by 30.
        a = np.deg2rad([0, 30, 60])
        f = np.stack([np.cos(a), np.sin(a)], axis=1)
        self.assertGreater(f[0] @ f[1], 0.85)
        self.assertGreater(f[1] @ f[2], 0.85)
        self.assertLess(f[0] @ f[2], 0.85)
        n = net([[(1, 0.5)], [(2, 0.5)], []])
        self.assertEqual(n.click(0)[0], [[0], [1], [2]])

    def test_bias_is_applied_once(self):
        x = net([[(1, 0.5), (2, 0.5)], [(3, 0.09)], [(3, 0.09)], []])
        self.assertIn(3, x.click(0)[0][2])
        self.assertEqual(x.click(0, hops=1)[0], [[0], [1, 2]])

    def test_local_gradient(self):
        # Fixed arrival times, no gradient through the binary graph. Compare with central differences.
        x = net([[(1, 0.4), (3, 0.1)], [(2, 0.3)], [(3, 0.11)], []])
        f = np.array([[1.0, 0.0]] * 4)
        old = np.array([x.Bn[3], x.W[1], x.W[3]])
        trace = np.array([1.0, 0.85**2, 1.0])

        def loss(v):
            logit = trace @ v / 0.1
            return 0.1 * (np.logaddexp(0.0, logit) - logit / (1 + np.exp(-15.0)))

        e = 1.0e-6 * np.eye(3)
        grad = np.array([loss(old + a) - loss(old - a) for a in e]) / 2.0e-6
        x.observe(0, f)
        new = np.array([x.Bn[3], x.W[1], x.W[3]])
        np.testing.assert_allclose(
            (old - new) * (trace @ trace) / 0.02, grad, atol=1.0e-8
        )

    def test_random_graph_partition(self):
        rng = np.random.default_rng(19)
        for k in range(10):
            n = 32
            row = np.arange(0, (n + 1) * 5, 5, dtype="i4")
            dst = rng.integers(0, n, n * 5, dtype="i4")
            w = rng.normal(0.05, 0.25, len(dst)).astype("f4")
            x = Network(row, dst, w, np.full(n, -0.16, "f4"))
            actual, stats = partition(self.dir, x, 4)
            expect = np.full(n, -1)
            gid = 0
            for seed in np.argsort(
                -np.maximum(w, 0).reshape(n, -1).sum(1), kind="stable"
            ):
                if expect[seed] != -1:
                    continue
                modified = w.copy()
                modified[expect[dst] >= 0] = 0
                alt = Network(row, dst, modified, x.Bn)
                ids = sum(alt.click(seed, 4)[0], [])
                expect[ids] = gid
                gid += 1
            np.testing.assert_array_equal(actual, expect)


if __name__ == "__main__":
    unittest.main()
