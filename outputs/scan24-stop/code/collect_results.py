"""Compile portable results. Only copy small outputs, never raw cameras, checkpoints or training caches."""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from evaluate import write_csv
from fit import Evidence
from make_review import TITLES, build
from pulse import Network


def cp(x, d):
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(x, d / x.name)


def package(root, out):
    out.mkdir(parents=True, exist_ok=True)
    raw = root / "scores"
    for pattern in ["*.csv", "*.json"]:
        for p in raw.glob(pattern):
            cp(p, out / "metrics")
    for p in (raw / "deploy").glob("*.npz"):
        cp(p, out / "deploy")
    (out / "models").mkdir(exist_ok=True)
    for k in ["ray_safe_BW", "knn_safe_BW", "ray_views_BW"]:
        with np.load(raw / "models" / f"{k}.npz") as f:
            np.savez_compressed(out / "models" / f"{k}.npz", **f)
    for k in ["ray", "knn"]:
        ev = Evidence(root / "data", k)
        net = ev.net
        p = ev.score("votes")
        np.savez_compressed(
            out / "models" / f"{k}_scores.npz",
            row=net.row,
            dst=net.dst,
            W=p,
            B=np.float32(-0.75),
        )
        assert np.array_equal(
            p >= 0.75, Network.load(raw / "models" / f"{k}_safe.npz").W == 1
        )
    summary = []
    cases = []
    for scene in ["scan24", *TITLES]:
        scene_base = root if scene == "scan24" else root / "more" / scene
        (out / "centers").mkdir(exist_ok=True)
        np.savez_compressed(
            out / "centers" / f"{scene}.npz",
            xyz=np.load(scene_base / "obs" / "scene.npz")["xyz"],
        )
        exp = root / "explore" / scene
        dest = out / "explore" / scene
        cp(exp / "metrics.json", dest)
        cp(exp / "clicks.csv", dest)
        if scene == "scan24":
            res = {
                k: v["total"]
                for k, v in json.loads((raw / "result.json").read_text()).items()
            }
            results = raw
        else:
            results = root / "more" / scene / "result"
            folder = out / "transfer" / scene
            for p in [
                "clicks.csv",
                "source.npz",
                "metrics.json",
                "knn_safe_graph.npz",
                "ray_safe_graph.npz",
            ]:
                cp(results / p, folder)
            if scene != "control24":
                cp(results.parent / "original.json", folder)
            res = json.loads((results / "metrics.json").read_text())["metrics"]
        res.update(json.loads((exp / "metrics.json").read_text()))
        extra = root / "conflict" / scene
        for path in extra.glob("*_graph.npz"):
            cp(path, out / "conflict" / scene)
        for name in ["metrics.json", "clicks.csv"]:
            cp(extra / name, out / "conflict" / scene)
        res.update(json.loads((extra / "metrics.json").read_text()))
        for method, d in res.items():
            cols = [
                "n",
                "IoU",
                "recall",
                "precision",
                "leaks",
                "leaks01",
                "leaks10",
                "clean50",
                "clean75",
                "singleton",
                "median_n",
                "median_t",
            ]
            summary.append(dict(scene=scene, method=method, **{k: d[k] for k in cols}))
        cases += [
            dict(
                scene=scene,
                **{
                    k: v[k]
                    for k in [
                        "method",
                        "src",
                        "view",
                        "window",
                        "point",
                        "x",
                        "y",
                        "seed",
                        "count",
                        "depth",
                        "iou",
                        "precision",
                        "recall",
                        "other_px",
                        "max_other",
                        "target_px",
                        "selected_px",
                        "hit_px",
                    ]
                },
            )
            for f in [results, exp, extra]
            for v in csv.DictReader(open(f / "clicks.csv"))
        ]
    write_csv(out / "metrics" / "all_scenes.csv", summary)
    write_csv(out / "metrics" / "all_clicks.csv", cases)
    build(root, out / "review.html")


if __name__ == "__main__":
    package(*(Path(a) for a in sys.argv[1:]))
