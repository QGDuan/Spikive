"""Validation only on the side wall. All scoring uses the same full-resolution CUDA renderer."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmark import Judge
from fit import Evidence, gates, radius

grid = {
    "feature": [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999],
    "local": [0.33, 0.50, 0.67, 0.80, 1.0, 1.25, 1.50, 1.75],
    "views": [0.42, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85],
    "votes": [0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9],
    "raw": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
}


def criterion(d):
    return d["IoU"] - 0.30 * d["leaks"] / d["n"]


def select(obs, root, out):
    out.mkdir(exist_ok=True, parents=True)
    radius(np.load(obs / "scene.npz")["xyz"], root)
    val = Judge(obs, 23, 43)
    data = {}
    chosen = {}
    for graph in ["ray", "knn"]:
        ev = Evidence(root, graph)
        for mode, levels in [
            ("hops", [4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32, 48, 64]),
            (
                "bias",
                [0.04, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7],
            ),
        ] + list(grid.items()):
            label = graph + "_" + mode
            data[label] = []
            if mode in grid:
                score = ev.score(mode)
            for par in levels:
                if mode == "hops":
                    net = ev.net
                elif mode == "bias":
                    net = replace(ev.net, Bn=np.full_like(ev.net.Bn, -par))
                else:
                    net = gates(ev.net, score >= par)
                d, _ = val.check(net, par if mode == "hops" else None)
                data[label].append({"param": par, "score": criterion(d), **d})
                print(
                    label,
                    par,
                    round(d["IoU"], 4),
                    d["leaks"],
                    d["clean75"],
                    d["median_t"],
                    flush=True,
                )
            best = max(data[label], key=lambda v: v["score"])
            print("winner", label, best, flush=True)
            chosen[label] = best["param"]
    (out / "validation.json").write_text(json.dumps(data, indent=2) + "\n")
    (out / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    select(*(Path(a) for a in sys.argv[1:]))
