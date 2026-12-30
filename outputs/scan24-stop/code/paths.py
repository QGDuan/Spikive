"""Measure the best route between reference seed pairs. Analysis only, never feeds the optimizer."""

import csv
import ctypes as ct
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from fit import Evidence
from native import ptr


def inspect(data, out):
    rows = [
        v for v in csv.DictReader(open(out / "clicks.csv")) if v["method"] == "ray_safe"
    ]
    seeds = np.array([int(v["seed"]) for v in rows])
    windows = np.array([int(v["window"]) for v in rows])
    results = {}
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "widest.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("bottleneck.cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        fn = ct.CDLL(str(so)).bottleneck
        p, k = ct.c_void_p, ct.c_int
        fn.argtypes = [k, p, p, p, k, p, p]
        fn.restype = None
        for kind in ["ray", "knn"]:
            ev = Evidence(data, kind)
            net = ev.net
            n = len(net.Bn)
            best = np.empty(n, "f4")
            par = np.empty(n, "i4")
            scores = {
                "frozen_3D": ev.score("feature"),
                "frozen_views": ev.score("views"),
                "probability": ev.score("votes"),
            }
            for branch, raw in scores.items():
                caps = np.ascontiguousarray(raw, dtype="f4")
                own = []
                others = []
                pair = []
                for i in range(0, 80, 5):
                    start = int(seeds[i])
                    fn(
                        n,
                        ptr(net.row),
                        ptr(net.dst),
                        ptr(caps),
                        start,
                        ptr(best),
                        ptr(par),
                    )
                    keep = windows == windows[i]
                    keep[i] = False
                    own.extend(best[seeds[keep]].tolist())
                    others.extend(best[seeds[windows != windows[i]]].tolist())
                    if i == 40:
                        target = int(seeds[35])
                        val = float(best[target])
                        while target != start:
                            e = int(par[target])
                            if e == -1:
                                break
                            prev = int(ev.pre[e])
                            pair.append(
                                dict(
                                    src=prev,
                                    dst=target,
                                    **{k: float(x[e]) for k, x in scores.items()},
                                )
                            )
                            target = prev
                key = kind + "_" + branch
                results[key] = dict(
                    min_own=min(own),
                    own_pairs=len(own),
                    max_other=max(others),
                    other_pairs=len(others),
                    unreachable_own=own.count(-2.0),
                    unreachable_other=others.count(-2.0),
                    example_9_to_8=val,
                    edges=len(pair),
                    route=list(reversed(pair)),
                )
                print(
                    key,
                    {k: v for k, v in results[key].items() if k != "route"},
                    flush=True,
                )
    (out / "bottlenecks.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    inspect(*(Path(a) for a in sys.argv[1:]))
