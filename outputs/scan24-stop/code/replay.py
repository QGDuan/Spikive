"""CPU replay. Accept any valid visible seed, independent of the test annotation file."""

import argparse
import json
from pathlib import Path

import numpy as np

from binary import Graph
from compile_graphs import Index
from pulse import Network


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument(
        "--scene",
        default="scan24",
        choices=[
            "scan24",
            "control24",
            "south",
            "kitchen",
            "train",
            "dtu15",
            "dtu23",
            "scan97",
        ],
    )
    p.add_argument(
        "--src", type=int, choices=[23, 25], default=23, help="for scan24 only"
    )
    p.add_argument(
        "--method",
        default="ray_safe",
        choices=[
            "ray_safe",
            "knn_safe",
            "ray_check",
            "knn_check",
            "ray_views",
            "knn_views",
            "fixed12",
            "ray_votes",
            "knn_votes",
            "ray_safe_BW",
            "knn_safe_BW",
            "ray_views_BW",
        ],
    )
    choose = p.add_mutually_exclusive_group()
    choose.add_argument("--seed", type=int)
    choose.add_argument(
        "--xy", nargs=2, type=int, help="zero-based (x,y). Default on scan24: 619 439."
    )
    engine = p.add_mutually_exclusive_group()
    engine.add_argument("--native", action="store_true", help="use g++")
    engine.add_argument(
        "--index",
        action="store_true",
        help="SCC lookup, same final set, no wave timing",
    )
    p.add_argument(
        "--out", type=Path, help="store Gaussian IDs in NumPy .npy; must be a new file"
    )
    p.add_argument(
        "--ply",
        type=Path,
        help="Export selected centers and original IDs as a new binary PLY file",
    )
    args = p.parse_args()
    name = args.method
    if args.scene == "scan24":
        base = args.root / "deploy"
        path = base / (name + ".npz")
        if name.endswith("_BW"):
            path = args.root / "models" / (name + ".npz")
        pick = base / f"pick{args.src}.npz"
        src = args.src
        xy = args.xy or [619, 439]
    else:
        if name not in ("ray_safe", "knn_safe", "ray_check", "knn_check"):
            p.error("new scenes provide safe and check models only")
        base = args.root / "transfer" / args.scene
        src = json.loads((base / "metrics.json").read_text())["metadata"]["pair"][0]
        pick = base / "source.npz"
        path = base / (name + "_graph.npz")
        xy = args.xy
        if args.seed is None and xy is None:
            p.error("use --xy x y or --seed n for a new scene")
    if name.endswith("_check"):
        path = args.root / "conflict" / args.scene / (name + "_graph.npz")
    if args.seed is None:
        x, y = xy
        with np.load(pick, allow_pickle=False) as f:
            ids = f["ids"]
        if not (0 <= x < ids.shape[1] and 0 <= y < ids.shape[0]):
            p.error("click outside the image")
        seed = int(ids[y, x])
    else:
        seed = args.seed
    if seed < 0:
        p.error("no Gaussian at query location")
    result = dict(
        scene=args.scene,
        view=src if args.seed is None else None,
        method=name,
        seed=seed,
    )
    if args.index:
        if name not in ("knn_safe", "ray_safe") or args.scene != "scan24":
            p.error("index available for scan24 ray_safe / knn_safe")
        hit = Index.load(base / f"{name}_index.npz").query(seed)
    else:
        if name.endswith("_BW"):
            model = Network.load(path)
            if args.native:
                from native import Fast

                hit, w, reads = Fast(model).click(seed)
            else:
                groups, reads = model.click(seed, None)
                hit = np.concatenate(groups).astype("i4")
                w = np.cumsum(list(map(len, groups)))
        else:
            g = Graph.load(path)
            if args.native:
                from native import FastGraph

                g = FastGraph(g)
            hit, w, reads = g.click(seed)
        result.update(
            rounds=len(w) - 1, per_wave=np.diff(np.r_[0, w]).tolist(), edge_reads=reads
        )
    result.update(count=len(hit))
    if args.out:
        with args.out.open("xb") as f:
            np.save(f, np.sort(hit))
    if args.ply:
        xyz = np.load(args.root / "centers" / (args.scene + ".npz"))["xyz"]
        sel = np.sort(hit)
        rec = np.empty(
            len(sel),
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("gaussian_id", "<i4")],
        )
        for i, k in enumerate("xyz"):
            rec[k] = xyz[sel, i]
        rec["gaussian_id"] = sel
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(sel)}",
            "property float x",
            "property float y",
            "property float z",
            "property int gaussian_id",
            "end_header",
            "",
        ]
        with args.ply.open("xb") as f:
            f.write(chr(10).join(header).encode("ascii"))
            rec.tofile(f)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
