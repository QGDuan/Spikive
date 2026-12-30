import unittest

import numpy as np

from binary import Graph
from compile_graphs import Index, condense
from native import Fast, FastGraph
from pulse import Network


class Stops(unittest.TestCase):
    def test_zero_and_combined(self):
        # 1 and 2 fire together. Individually subthreshold inputs can activate 3.
        row = np.array([0, 2, 3, 4, 4], "i4")
        dst = np.array([1, 2, 3, 3], "i4")
        b = np.full(4, -0.5, "f4")
        net = Network(row, dst, np.array([0.9, 0.9, 0.3, 0.3], "f4"), b)
        self.assertEqual(net.click(0)[0], [[0], [1, 2], [3]])
        self.assertEqual(net.click(1)[0], [[1]])
        net.W[3] = -0.6
        self.assertEqual(net.click(0)[0], [[0], [1, 2]])
        self.assertRaises(ValueError, Graph.compile, net)

    def test_cycle_and_chain(self):
        g = Graph(np.array([0, 1, 2, 3, 4, 5, 6, 6]), np.array([1, 2, 3, 4, 5, 0]))
        for fn in (g, FastGraph(g)):
            self.assertEqual(fn.click(0)[1].tolist(), [1, 2, 3, 4, 5, 6])
            self.assertEqual(fn.click(6)[0].tolist(), [6])
            self.assertRaises(ValueError, fn.click, -1)
        ix = Index(*condense(g))
        self.assertEqual(set(ix.query(2)), set(range(6)))

    def test_sum_guard(self):
        from fit import fit

        n = 41
        row = np.minimum(np.arange(n + 1), n - 1).astype("i4")
        net = Network(
            row,
            np.full(n - 1, n - 1, "i4"),
            np.full(n - 1, 0.8, "f4"),
            np.full(n, -0.08, "f4"),
        )
        pos = np.arange(n - 1) < 1
        trained, stats = fit(net, pos, device="cpu")
        self.assertEqual(stats["exposed"], 0)
        self.assertTrue(trained.W[0] + trained.Bn[-1] > 0)
        self.assertLess(sum(np.maximum(trained.W[1:], 0)) + trained.Bn[-1], 0)
        self.assertTrue(np.array_equal(net.W, np.full(n - 1, 0.8, "f4")))

    def test_rim(self):
        from fit import gates
        from stopping import Rim

        net = Network(
            np.array([0, 1, 2, 3, 3]),
            np.array([1, 2, 3]),
            np.zeros(3),
            np.full(4, -0.5),
        )
        p = np.array([True, False, True])
        hit = Rim(gates(net, p), gates(net, ~p)).click(0)[0]
        self.assertEqual(hit.tolist(), [0, 1, 2])

    def test_cpu_reference(self):
        rand = np.random.default_rng(24)
        n = 67
        net = Network(
            np.arange(n + 1) * 6,
            rand.integers(0, n, n * 6),
            rand.uniform(-1, 1, n * 6),
            -rand.uniform(0.03, 0.8, n),
        )
        # Use the same float32 storage as the saved networks.
        net.W = net.W.astype("f4")
        net.Bn = net.Bn.astype("f4")
        fast = Fast(net)
        for s in range(n):
            for t in (0, 1, 3, None):
                waves, reads = net.click(s, t)
                ids, end, m = fast.click(s, t)
                np.testing.assert_array_equal(ids, np.concatenate(waves))
                np.testing.assert_array_equal(end, np.cumsum(list(map(len, waves))))
                self.assertEqual(m, reads)


if __name__ == "__main__":
    unittest.main()
