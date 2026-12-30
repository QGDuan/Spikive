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

    def click(self, seed, hops=4):
        """One query. No feature access, neural model loads or full-scene loops."""
        waves, reads, _ = self._run(seed, hops)
        return waves, reads

    def observe(self, seed, unit_f, hops=4, eta=0.02, tau=0.10, teacher=None):
        """One discrete training event. Apply online updates only after the causal rollout.
        unit_f: pre-normalized, fixed FHGS features. Optional teacher: one feature for this event.
        The local loss uses the first firing voltage, or the last input if the cell never fired.
        The arrival times are treated as constants. No BPTT or optimizer state.
        """
        if tau <= 0 or eta < 0 or unit_f.ndim != 2 or len(unit_f) != len(self.Bn):
            raise ValueError("invalid training inputs")
        trace = {}
        waves, reads, state = self._run(seed, hops, trace)
        if not state:
            return waves, reads, 0
        ref = np.asarray(unit_f[seed] if teacher is None else teacher, dtype=np.float64)
        if (
            ref.shape != (unit_f.shape[1],)
            or not np.isfinite(ref).all()
            or np.linalg.norm(ref) < 1.0e-8
        ):
            raise ValueError("a nonzero finite teacher is required")
        ref = ref / np.linalg.norm(ref)
        ids = np.fromiter(state, dtype=np.int64)
        valid = np.isfinite(unit_f[ids]).all(1) & (
            np.linalg.norm(unit_f[ids], axis=1) > 1.0e-8
        )
        ids = ids[valid]
        sim = unit_f[ids] @ ref
        y = 1.0 / (1 + np.exp(np.clip(100 * (0.85 - sim), -60.0, 60.0)))
        z = np.array([state[i][1] for i in ids]) + self.Bn[ids]
        p = 1.0 / (1 + np.exp(np.clip(-z / tau, -60.0, 60.0)))
        # For fixed arrival times, -grad of tau * BCE is y-p times [1, eligibility].
        # Normalize once per receiver so many coincident weak inputs cannot explode the step.
        for i, err in zip(ids, y - p):
            t, _ = state[i]
            active = [(e, self.decay ** (t - arrival)) for arrival, e in trace[i]]
            step = eta * err / (1.0 + sum(q * q for _, q in active))
            self.Bn[i] = min(-0.02, max(-1.0, float(self.Bn[i]) + step))
            for e, q in active:
                self.W[e] = min(1.0, max(-1.0, float(self.W[e]) + step * q))
        return waves, reads, len(ids)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    args = argparse.ArgumentParser(
        description="Activate a Gaussian using its zero-based circuit index."
    )
    args.add_argument("seed", nargs="?", type=int, default=18343)
    args.add_argument(
        "--model", type=Path, default=Path(__file__).with_name("s10u.npz")
    )
    args.add_argument("--hops", type=int, default=4)
    options = args.parse_args()
    net = Network.load(options.model)
    waves, reads = net.click(options.seed, options.hops)
    for t, ids in enumerate(waves):
        print("tick", t, ids)
    print("activated", sum(map(len, waves)), "edge reads", reads)
