"""Export conventional XYZ/RGB PLY with scene-local IDs, not a Gaussian checkpoint."""

import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def write(path, xyz, labels, stable=None):
    assert len(xyz) == len(labels)
    palette = np.random.default_rng(24).integers(
        36, 241, (int(labels.max()) + 2, 3), dtype="u1"
    )
    palette[0] = [108, 108, 108]
    fields = (
        [(k, "f4") for k in ("x", "y", "z")]
        + [(k, "u1") for k in ("red", "green", "blue")]
        + [("cluster_id", "i4"), ("row_id", "i4")]
    )
    if stable is not None:
        fields.append(("stable_id", "i4"))
    rec = np.empty(len(labels), dtype=fields)
    for i, p in enumerate("xyz"):
        rec[p] = xyz[:, i]
    for i, p in enumerate(["red", "green", "blue"]):
        rec[p] = palette[labels + 1, i]
    rec["cluster_id"] = labels
    rec["row_id"] = np.arange(len(labels))
    if stable is not None:
        rec["stable_id"] = stable
    PlyData([PlyElement.describe(rec, "vertex")], text=False).write(str(path))


def export(r):
    for name in ["joint", "matched", "efficient"]:
        folder = r / name
        for p in sorted((folder / "gs_model").glob("gs_[0-9]*.ply")):
            it = int(p.stem.split("_")[1])
            rec = PlyData.read(str(p))["vertex"].data
            xyz = np.stack([rec[c] for c in "xyz"], 1)
            with np.load(folder / "clusters" / f"{it:06d}.npz") as z:
                write(
                    folder / f"clusters_{it}.ply", xyz, z["label"], z.get("stable_id")
                )
    d = r / "dtu"
    path = d / "scene.npz"
    if path.is_file():
        write(d / "clusters_30000.ply", np.load(path)["xyz"], np.load(d / "labels.npy"))


if __name__ == "__main__":
    export(Path(sys.argv[1]))
