"""The deployable model contains only the passable subgraph. No threshold or feature read at click time."""

import numpy as np


class Graph:
    def __init__(self, row, dst):
        if (
            row.ndim != 1
            or dst.ndim != 1
            or len(row) < 2
            or row.dtype.kind not in "iu"
            or dst.dtype.kind not in "iu"
        ):
            raise ValueError("expected integer CSR")
        if (
            len(row) >= 2**31
            or len(dst) >= 2**31
            or row[0] != 0
            or row[-1] != len(dst)
            or np.any(row[1:] < row[:-1])
            or np.any(dst < 0)
            or np.any(dst >= len(row) - 1)
        ):
            raise ValueError("malformed graph")
        self.row = np.ascontiguousarray(row, dtype="i4")
        self.dst = np.ascontiguousarray(dst, dtype="i4")
        self.n = len(row) - 1

    @classmethod
    def compile(cls, net):
        if not ((net.Bn == -0.5).all() and np.all((net.W == 0) | (net.W == 1))):
            raise ValueError("only OR networks can be compacted")
        good = net.W == 1
        ptr = np.zeros(len(good) + 1, "i4")
        np.cumsum(good, out=ptr[1:])
        return cls(ptr[net.row], net.dst[good])

    @classmethod
    def load(cls, p):
        with np.load(p, allow_pickle=False) as a:
            return cls(a["row"], a["dst"])

    def save(self, p):
        np.savez_compressed(p, row=self.row, dst=self.dst)

    def click(self, seed):
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < self.n:
            raise ValueError("invalid seed")
        result = [int(seed)]
        seen = set(result)
        start = 0
        ends = [1]
        reads = 0
        while start < len(result):
            end = len(result)
            for j in result[start:end]:
                left, right = int(self.row[j]), int(self.row[j + 1])
                reads += right - left
                for i in self.dst[left:right].tolist():
                    if i not in seen:
                        seen.add(i)
                        result.append(i)
            if len(result) > end:
                ends.append(len(result))
            start = end
        return np.array(result, "i4"), np.array(ends, "i4"), reads


def seed_at(g, pick, x, y, snap=False):
    """By default use the dominant visible Gaussian at exactly this pixel.
    Optional recovery changes the seed, never the graph. Uses only 4 adjacent pixels.
    """
    h, w = pick.shape
    if not 0 <= x < w or not 0 <= y < h:
        raise ValueError("outside image")
    s = int(pick[y, x])
    if s < 0 or s >= g.n:
        raise ValueError("no Gaussian at this pixel")
    if snap and g.row[s] == g.row[s + 1]:
        around = [
            int(pick[b, a])
            for a, b in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
            if 0 <= a < w and 0 <= b < h and 0 <= int(pick[b, a]) < g.n
        ]
        if around:
            candidate = max(around, key=lambda j: int(g.row[j + 1] - g.row[j]))
            if g.row[candidate] != g.row[candidate + 1]:
                return candidate
    return s
