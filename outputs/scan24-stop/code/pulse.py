"""Discrete GSN. NumPy only. W is stored in source-major CSR order, Bn is a negative bias."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Network:
    row: np.ndarray
    dst: np.ndarray
    W: np.ndarray
    Bn: np.ndarray
    decay: float = 0.85

    def __post_init__(self):
        n = len(self.Bn)
        if (
            not 0 <= self.decay <= 1
            or self.row.shape != (n + 1,)
            or self.row[0] != 0
            or self.row[-1] != len(self.W)
            or np.any(self.row[1:] < self.row[:-1])
            or self.dst.shape != self.W.shape
            or self.Bn.ndim != 1
            or self.W.ndim != 1
            or self.dst.dtype.kind not in "iu"
            or self.row.dtype.kind not in "iu"
            or self.Bn.dtype.kind != "f"
            or self.W.dtype.kind != "f"
            or np.any((self.dst < 0) | (self.dst >= n))
            or not np.isfinite(self.W).all()
            or not np.isfinite(self.Bn).all()
            or np.any(self.Bn >= 0)
        ):
            raise ValueError("invalid circuit or nonnegative resting bias")

    def save(self, path):
        np.savez(
            path, row=self.row, dst=self.dst, W=self.W, Bn=self.Bn, decay=self.decay
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(a["row"], a["dst"], a["W"], a["Bn"], float(a["decay"]))

    def _run(self, seed, hops, trace=None):
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < len(self.Bn):
            raise ValueError("invalid seed")
        if hops is not None and (not isinstance(hops, (int, np.integer)) or hops < 0):
            raise ValueError("invalid hop limit")
        seed = int(seed)
        fired = {seed}
        waves = [[seed]]
        # Per-query scratch only. Absent neurons have zero potential.
        state = {}
        reads = 0
        while hops is None or len(waves) <= hops:
            t = len(waves)
            inputs = {}
            for j in waves[-1]:
                start, end = int(self.row[j]), int(self.row[j + 1])
                reads += end - start
                for e in range(start, end):
                    i = int(self.dst[e])
                    if i in fired:
                        continue
                    inputs[i] = inputs.get(i, 0.0) + float(self.W[e])
                    if trace is not None:
                        trace.setdefault(i, []).append((t, e))
            new = []
            for i, current in inputs.items():
                last, u = state.get(i, (t, 0.0))
                u = self.decay ** (t - last) * u + current
                state[i] = (t, u)
                if u + float(self.Bn[i]) >= 0:
                    new.append(i)
                    fired.add(i)
            if not new:
                break
            waves.append(new)
        return waves, reads, state

    def click(self, seed, hops=None):
        """One query. No feature access, neural model loads or full-scene loops."""
        waves, reads, _ = self._run(seed, hops)
        return waves, reads
