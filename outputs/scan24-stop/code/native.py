import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from pulse import Network

T = None


def load():
    global T
    if T is None:
        with tempfile.TemporaryDirectory() as d:
            library = Path(d) / "pulse.so"
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-fPIC",
                    "-std=c++17",
                    "-shared",
                    str(Path(__file__).with_name("propagate.cpp")),
                    "-o",
                    str(library),
                ],
                check=True,
            )
            lib = ct.CDLL(str(library))
            fn = lib.propagate
            fn.library = lib
            k = ct.c_int
            p = ct.c_void_p
            fn.argtypes = [k, p, p, p, p, ct.c_double, k, k, p, k, p, p, p, p]
            fn.restype = ct.c_longlong
            T = fn
    return T


def ptr(a):
    return a.ctypes.data


class Fast:
    """One instance per decode thread, persistent typed arrays, no feature inputs."""

    def __init__(self, net):
        self.run = load()
        n = len(net.Bn)
        if len(net.W) >= 2**31 or n >= 2**31:
            raise ValueError("int32 limit")
        self.arr = [
            np.ascontiguousarray(a, dtype=dt)
            for a, dt in zip(
                [net.row, net.dst, net.W, net.Bn], ["i4", "i4", "f4", "f4"]
            )
        ]
        self.net = Network(*self.arr, net.decay)
        self.n = n
        self.args = (n, *[ptr(a) for a in self.arr], float(net.decay))
        self.scratch = np.zeros((n, 4), "i8")
        self.stamp = 0
        self.out = np.empty(n, "i4")
        self.wave = np.empty(n + 1, "i4")
        self.touched = np.empty(n, "i4")
        self.ticks = np.empty(1, "i4")
        self.buffers = tuple(
            ptr(v) for v in [self.out, self.wave, self.touched, self.ticks]
        )
        self.address = ptr(self.scratch)

    def click(self, seed, hops=None):
        if not 0 <= seed < self.n or (hops is not None and not 0 <= hops < 2**31):
            raise ValueError("invalid click")
        if self.stamp >= 2**31 - 1:
            self.scratch.fill(0)
            self.stamp = 0
        self.stamp += 1
        reads = self.run(
            *self.args,
            int(seed),
            -1 if hops is None else int(hops),
            self.address,
            self.stamp,
            *self.buffers,
        )
        t = int(self.ticks[0])
        return self.out[: self.wave[t]].copy(), self.wave[: t + 1].copy(), reads


class FastGraph:
    """Native execution of binary.Graph with a reusable visitation stamp."""

    def __init__(self, graph):
        self.graph = graph
        self.n = n = graph.n
        self.seen = np.zeros(n, "i4")
        self.stamp = 0
        self.out = np.empty(n, "i4")
        self.wave = np.empty(n + 1, "i4")
        self.ticks = np.empty(1, "i4")
        self.run = load().library.spread
        p, k = ct.c_void_p, ct.c_int
        self.run.argtypes = [p, p, k, p, k, p, p, p]
        self.run.restype = ct.c_longlong
        self.a = ptr(graph.row), ptr(graph.dst)
        self.b = ptr(self.out), ptr(self.wave), ptr(self.ticks)

    def click(self, seed):
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < self.n:
            raise ValueError("invalid seed")
        self.stamp += 1
        if self.stamp >= 2**31:
            self.seen.fill(0)
            self.stamp = 1
        reads = self.run(*self.a, int(seed), ptr(self.seen), self.stamp, *self.b)
        t = int(self.ticks[0])
        return self.out[: self.wave[t]].copy(), self.wave[: t + 1].copy(), reads
