"""Post hoc seed diagnostics. Test a one-pixel rescue and also measure its false selections outside the windows."""

import json
import sys
from pathlib import Path

import numpy as np

from benchmark import Judge, describe, polygons
from binary import Graph, seed_at
from evaluate import write_csv
from pulse import Network


def inspect_seeds(obs, out):
    summary = {}
    tasks = [Judge(obs, s, d, "test") for s, d in [(23, 43), (25, 42)]]
    rows = []
    for name in ["ray_safe", "knn_safe"]:
        net = Network.load(out / "models" / f"{name}.npz")
        graph = Graph.compile(net)
        for direction in ["inner", "outer"]:
            for snap in [False, True]:
                cases = []
                for a in tasks:
                    pick = np.load(obs / f"pick{a.src}.npz")["ids"]
                    a.q = []
                    for idx, p in enumerate(polygons("test", a.src), 1):
                        du, dv = (
                            (0.05, 0.05)
                            if direction == "inner"
                            else (
                                -2 / np.linalg.norm(p[1] - p[0]),
                                -2 / np.linalg.norm(p[3] - p[0]),
                            )
                        )
                        for pt, (u, v) in enumerate(
                            [(du, 0.5), (1 - du, 0.5), (0.5, dv), (0.5, 1 - dv)]
                        ):
                            x, y = np.rint(
                                (p[0] * (1 - u) + p[1] * u) * (1 - v)
                                + (p[3] * (1 - u) + p[2] * u) * v
                            ).astype(int)
                            seed = seed_at(graph, pick, x, y, snap)
                            a.q.append(
                                dict(
                                    src=a.src,
                                    view=a.dst,
                                    window=idx,
                                    point=pt,
                                    x=int(x),
                                    y=int(y),
                                    seed=seed,
                                    initial=int(pick[y, x]),
                                    changed=int(pick[y, x] != seed),
                                )
                            )
                    _, q = a.check(net)
                    cases += q
                label = f"{name}_{direction}_{int(snap)}"
                d = describe(cases, cases)
                z = {k: d[k] for k in ["n", "leaks", "singleton"]}
                z.update(
                    seed_changes=sum(v["changed"] for v in cases),
                    covered_10pc=sum(v["recall"] >= 0.1 for v in cases),
                    any_target=sum(v["hit_px"] > 0 for v in cases),
                    any_window=sum(v["hit_px"] + v["other_px"] > 0 for v in cases),
                )
                if direction == "inner":
                    z.update(IoU=d["IoU"], clean75=d["clean75"], clean50=d["clean50"])
                summary[label] = z
                rows.extend(
                    dict(method=name, position=direction, snap=int(snap), **q)
                    for q in cases
                )
                print(label, z, flush=True)
    write_csv(out / "seed_checks.csv", rows)
    (out / "seed_checks.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    inspect_seeds(*(Path(a) for a in sys.argv[1:]))
