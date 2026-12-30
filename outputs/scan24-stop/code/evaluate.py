"""Run fixed hypotheses. No fitting uses the test windows."""

import csv
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmark import Judge, describe
from extra import fixed12, selfscale
from fit import Evidence, bias_optimal, fit, gates


def models(obs, root, c):
    net, sim = fixed12(obs)
    yield "fixed12", gates(net, sim >= c["fixed12"]), None, {}
    yield "fixed12_085", gates(net, sim >= 0.85), None, {}
    for kind in ["knn", "ray"]:
        ev = Evidence(root, kind)
        net = ev.net
        yield kind + "_base", net, None, {}
        yield kind + "_hops", net, c[kind + "_hops"], {}
        yield (
            kind + "_bias",
            replace(net, Bn=np.full_like(net.Bn, -c[kind + "_bias"])),
            None,
            {},
        )
        for mode in ["feature", "local", "scale", "views", "votes", "safe", "raw"]:
            label = kind + "_" + mode
            s = (
                selfscale(ev)
                if mode == "scale"
                else ev.score("votes" if mode == "safe" else mode)
            )
            good = s >= c[label]
            yield label, gates(net, good), None, {}
            for learn in {
                "votes": ["B", "Bopt", "W", "BW"],
                "feature": ["BW"],
                "local": ["BW"],
                "scale": ["BW"],
                "safe": ["BW"],
            }.get(mode, []):
                if learn == "Bopt":
                    m, info = bias_optimal(net, good)
                else:
                    m, info = fit(net, good, learn)
                assert np.array_equal(m.row, net.row) and np.array_equal(m.dst, net.dst)
                yield label + "_" + learn, m, None, info


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def feature_hash(obs):
    return hashlib.sha256(np.load(obs / "scene.npz")["f"].tobytes()).hexdigest()


def evaluate(obs, root, out):
    tables = json.loads((out / "frozen.json").read_text())
    hash0 = feature_hash(obs)
    summary = {}
    (out / "predictions").mkdir(exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    tasks = [Judge(obs, s, d, "test") for s, d in [(23, 43), (25, 42)]]
    rows = []
    for label, m, h, info in models(obs, root, tables):
        by = {}
        case = []
        for a in tasks:
            d, q = a.check(m, h, save=out / "predictions" / f"{label}_{a.src}.npz")
            by[str(a.src)] = d
            case += q
        rows.extend([dict(method=label, **q) for q in case])
        d = describe(case, case)
        d["median_reads"] = float(np.median([v["reads"] for v in case]))
        d["center_iou"] = float(np.mean([v["iou"] for v in case if v["point"] == 0]))
        d["center_leaks"] = sum((v["other_px"] > 0 and v["point"] == 0) for v in case)
        d["window_leaks"] = len({v["window"] for v in case if v["other_px"] > 0})
        summary[label] = dict(total=d, views=by, fit=info)
        print(
            label,
            *[
                round(d[k], 4)
                for k in (
                    "IoU",
                    "recall",
                    "precision",
                    "leaks",
                    "leaks01",
                    "leaks10",
                    "clean50",
                    "clean75",
                    "median_t",
                    "max_t",
                    "median_n",
                )
            ],
            flush=True,
        )
        if (
            label.endswith(("_BW", "_W", "_base", "_votes", "_safe", "_scale"))
            or label == "fixed12"
        ):
            m.save(out / "models" / f"{label}.npz")
        (out / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert feature_hash(obs) == hash0
    write_csv(out / "clicks.csv", rows)
    write_csv(
        out / "summary.csv",
        [dict(method=name, **d["total"]) for name, d in summary.items()],
    )
    print("unchanged", hash0)


if __name__ == "__main__":
    evaluate(*(Path(x) for x in sys.argv[1:]))
