"""CPU propagation only. Use identical fixed prompts in a random, interleaved order."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from cuda_check import graph_controls
from pulse import Network


def main(d):
    net = Network.load(d / "dtu24.npz")
    direct, knn, _ = graph_controls(d, net)
    results = json.loads((d / "radius.json").read_text())
    points = [s["seed"] for s in json.loads((d / "trace.json").read_text())]
    rng = np.random.default_rng(200)
    methods = {"KNN": knn, "rays": direct, "trained": net}
    elapsed = {}
    for k in methods:
        elapsed[k] = np.empty((len(points), 6, 5))
    for circuit in methods.values():
        for seed in points[:6]:
            circuit.click(seed, 12)
    tasks = [
        (k, j, i, r)
        for k in methods
        for j in range(6)
        for i in range(len(points))
        for r in range(5)
    ]
    rng.shuffle(tasks)
    for k, j, i, r in tasks:
        hops = results[k]["hops"][j]
        circuit = methods[k]
        seed = points[i]
        start = time.perf_counter_ns()
        waves, reads = circuit.click(seed, hops)
        dt = time.perf_counter_ns() - start
        assert sum(map(len, waves)) == results[k]["sizes"][i][j]
        elapsed[k][i, j, r] = dt / 1e6
        del waves
    summary = {}
    for k, data in elapsed.items():
        timing = np.median(data, 2)
        summary[k] = {
            "hops": results[k]["hops"],
            "p50_ms": np.median(timing, 0).tolist(),
            "p95_ms": np.quantile(timing, 0.95, axis=0).tolist(),
            "median_per_click_ms": timing.tolist(),
        }
        print(
            k,
            np.round(np.median(timing, 0), 4),
            np.round(np.quantile(timing, 0.95, axis=0), 4),
        )
    (d / "control_time.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
