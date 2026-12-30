"""Interleave warm single-thread CPU queries on the same clicks. Does not include rendering."""

import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from binary import Graph
from compile_graphs import Index
from native import Fast, FastGraph
from pulse import Network


def run(out):
    rows = list(csv.DictReader(open(out / "clicks.csv")))
    seeds = [int(r["seed"]) for r in rows if r["method"] == "ray_safe"]
    assert len(seeds) == 160
    engines = {}
    for name in [
        "fixed12",
        "knn_safe",
        "ray_safe",
        "ray_views",
        "knn_views",
        "ray_votes",
        "knn_votes",
    ]:
        engines[name] = FastGraph(Graph.load(out / "deploy" / f"{name}.npz")).click
    for name in ["knn_safe_BW", "ray_safe_BW", "ray_views_BW", "knn_base", "ray_base"]:
        engines[name] = Fast(Network.load(out / "models" / f"{name}.npz")).click
    for name in ["knn_safe", "ray_safe"]:
        engines[name + "_index"] = Index.load(
            out / "deploy" / f"{name}_index.npz"
        ).query
    rng = np.random.default_rng(24)
    for f in engines.values():
        for s in seeds:
            f(s)
    results = {k: [] for k in engines}
    reads = {k: [] for k in engines}
    schedule = [(i, k) for i in range(len(seeds)) for k in engines]
    gc.disable()
    for trial in range(7):
        rng.shuffle(schedule)
        for i, k in schedule:
            fn = engines[k]
            s = seeds[i]
            t = time.perf_counter_ns()
            v = fn(s)
            dt = time.perf_counter_ns() - t
            results[k].append(dt / 1000)
            if isinstance(v, tuple):
                reads[k].append(v[2])
    gc.enable()
    table = {}
    for name, v in results.items():
        p50, p95, p99 = np.percentile(v, [50, 95, 99])
        table[name] = dict(
            n=len(v),
            p50_us=float(p50),
            p95_us=float(p95),
            p99_us=float(p99),
            median_reads=float(np.median(reads[name])) if reads[name] else None,
        )
        print(name, table[name], flush=True)
    (out / "timing.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
