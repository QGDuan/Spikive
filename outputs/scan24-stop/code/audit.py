"""Offline checks on the distributable. No data volumes or GPU needed."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from binary import Graph
from compile_graphs import Index
from native import Fast, FastGraph
from pulse import Network


def main(root):
    rows = list(csv.DictReader(open(root / "metrics/all_clicks.csv")))
    summary = list(csv.DictReader(open(root / "metrics/all_scenes.csv")))
    for line in summary:
        part = [
            r
            for r in rows
            if r["method"] == line["method"] and r["scene"] == line["scene"]
        ]
        assert len(part) == int(line["n"])
        assert abs(np.mean([float(r["iou"]) for r in part]) - float(line["IoU"])) < 1e-8
        assert sum(int(q["other_px"]) > 0 for q in part) == int(line["leaks"])
        for r in part:
            union = int(r["selected_px"]) + int(r["target_px"]) - int(r["hit_px"])
            assert abs(int(r["hit_px"]) / union - float(r["iou"])) < 1e-9
    print("Recomputed", len(summary), "rows using", len(rows), "individual predictions")
    for name in ("ray", "knn"):
        p = root / "models" / f"{name}_scores.npz"
        with np.load(p) as data:
            good = (data["W"] + data["B"]) >= 0.0
            g = Graph.load(root / "deploy" / f"{name}_safe.npz")
            assert np.array_equal(data["dst"][good], g.dst)
            assert np.array_equal(np.r_[0, good.cumsum()][data["row"]], g.row)
        index = Index.load(root / "deploy" / f"{name}_safe_index.npz")
        f = FastGraph(g)
        for v in rows:
            if v["scene"] == "scan24" and v["method"] == name + "_safe":
                seed = int(v["seed"])
                ids, w, _ = f.click(seed)
                assert np.array_equal(np.sort(ids), np.sort(index.query(seed)))
                assert len(ids) == int(v["count"]) and len(w) - 1 == int(v["depth"])
    for folder in sorted((root / "transfer").iterdir()):
        if not folder.is_dir():
            continue
        meta = json.loads((folder / "metrics.json").read_text())["metadata"]
        assert not set(meta["pair"]) & set(meta["train"])
        assert meta["sha256_before"] == meta["sha256_after"] == meta["sha256_eval"]
        pick = np.load(folder / "source.npz")["ids"]
        for name in ["knn_safe", "ray_safe"]:
            f = FastGraph(Graph.load(folder / f"{name}_graph.npz"))
            q = [v for v in rows if v["scene"] == folder.name and v["method"] == name]
            assert len(q) == meta["nclicks"]
            for v in q:
                s = int(pick[int(v["y"]), int(v["x"])])
                assert s == int(v["seed"])
                assert (len(f.click(s)[0]) if s >= 0 else 0) == int(v["count"])
        print(folder.name, meta["nclicks"], "seeds verified on both graphs")
    for path in sorted((root / "conflict").glob("*/*_graph.npz")):
        name = path.stem[:-6]
        f = FastGraph(Graph.load(path))
        q = [r for r in rows if r["scene"] == path.parent.name and r["method"] == name]
        assert q
        for r in q:
            assert len(f.click(int(r["seed"]))[0]) == int(r["count"])
    print("Checked compiled graphs with separation evidence")
    for p in (root / "models").glob("*_BW.npz"):
        f = Fast(Network.load(p))
        q = [
            v
            for v in csv.DictReader(
                open(
                    root
                    / "metrics"
                    / ("stress.csv" if "views" in p.stem else "clicks.csv")
                )
            )
            if v["method"] == p.stem and v.get("split", "main") == "main"
        ]
        assert len(q) == 160
        for v in q:
            hit, t, reads = f.click(int(v["seed"]))
            assert (len(hit), len(t) - 1, reads) == tuple(
                int(v[k]) for k in ["count", "depth", "reads"]
            )
        print(p.stem, len(q), "clicks verified")
    print("PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
