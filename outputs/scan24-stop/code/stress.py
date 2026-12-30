"""Additional checks after the main locked evaluation. Thresholds unchanged."""

import json
import sys
from pathlib import Path

import numpy as np

from benchmark import Judge, describe, polygons
from evaluate import write_csv
from fit import Evidence, fit
from pulse import Network


def stress(obs, data, out):
    c = json.loads((out / "frozen.json").read_text())
    tests = [Judge(obs, s, d, "test") for s, d in [(23, 43), (25, 42)]]
    origs = [a.q for a in tests]
    outer = []
    for a in tests:
        clicks = []
        ids = np.load(obs / f"pick{a.src}.npz")["ids"]
        for idx, p in enumerate(polygons("test", a.src), 1):
            for pt, (u, v) in enumerate(
                [(0.05, 0.5), (0.95, 0.5), (0.5, 0.05), (0.5, 0.95)]
            ):
                x, y = np.rint(
                    (p[0] * (1 - u) + p[1] * u) * (1 - v)
                    + (p[3] * (1 - u) + p[2] * u) * v
                ).astype(int)
                s = int(ids[y, x])
                assert s >= 0
                clicks.append(
                    dict(
                        src=a.src,
                        view=a.dst,
                        window=idx,
                        point=pt,
                        x=int(x),
                        y=int(y),
                        seed=s,
                    )
                )
        outer.append(clicks)
    summary = {}
    rows = []

    def check(name, m, additional=False):
        for split, qs in [("main", origs), ("border", outer)]:
            if split == "main" and not additional:
                continue
            case = []
            for a, q in zip(tests, qs):
                a.q = q
                _, z = a.check(
                    m, save=out / "predictions" / f"{split}_{name}_{a.src}.npz"
                )
                case += z
            d = describe(case, case)
            d["below50"] = sum(z["iou"] < 0.5 for z in case)
            d["no_mask"] = sum(z["selected_px"] == 0 for z in case)
            d["low_recall"] = sum(z["recall"] < 0.1 for z in case)
            print(
                name,
                split,
                round(d["IoU"], 4),
                d["leaks"],
                d["clean75"],
                d["no_mask"],
                d["below50"],
                flush=True,
            )
            summary.setdefault(name, {})[split] = d
            rows.extend([dict(method=name, split=split, **q) for q in case])

    check("fixed12", Network.load(out / "models" / "fixed12.npz"))
    for kind in ["knn", "ray"]:
        ev = Evidence(data, kind)
        for mode in ["safe", "safe_BW", "votes", "votes_BW", "views"]:
            name = kind + "_" + mode
            if mode == "views":
                from fit import gates

                net = gates(ev.net, ev.score("views") >= c[name])
                net.save(out / "models" / f"{name}.npz")
            else:
                net = Network.load(out / "models" / f"{name}.npz")
            check(name, net)
        for src, learn in [("views", "BW"), ("safe", "W")]:
            name = kind + "_" + src
            net, info = fit(
                ev.net,
                ev.score("views" if src == "views" else "votes") >= c[name],
                learn,
            )
            label = name + "_" + learn
            net.save(out / "models" / f"{label}.npz")
            summary[label] = dict(fit=info)
            check(label, net, True)
    write_csv(out / "stress.csv", rows)
    (out / "stress.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    stress(*(Path(a) for a in sys.argv[1:]))
