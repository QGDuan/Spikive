"""Integrity, identity, cluster and timing checks on saved results. Requires no scene drives."""

import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

from pulse import Network
from replay import query


def main(r):
    checks = {}
    for name in ["joint", "matched", "efficient", "dtu"]:
        folder = r / name
        log = folder / "history.jsonl"
        row = {}
        if log.exists():
            h = [json.loads(line) for line in log.read_text().splitlines()]
            interval = 20 if name == "efficient" else 10
            assert [v["it"] for v in h] == list(range(100, 1001, interval))
            edge_changes = []
            prev = 0
            for v in h:
                it = v["it"]
                n = v["n"]
                snap = np.load(folder / "clusters" / f"{it:06d}.npz")
                y = snap["label"]
                assert (
                    len(y) == n and (y >= -1).all() and np.max(snap["anchor_ids"]) < n
                )
                sizes = np.bincount(y[y >= 0])
                assert (
                    len(sizes) == v["groups"] and np.sum(sizes >= 2) == v["nontrivial"]
                )
                assert (
                    np.sum(sizes[sizes >= 2]) == v["grouped_nodes"]
                    and (y < 0).sum() == v["unobserved"]
                )
                if "stable_id" in snap:
                    uid = snap["stable_id"]
                    assert np.all(np.diff(uid) > 0) and len(uid) == n
                    if prev and prev != n:
                        assert v["carried"] > 0
                        edge_changes.append((it, v["carried"]))
                prev = n
                if (folder / f"network_{it}.npz").exists():
                    m = Network.load(folder / f"network_{it}.npz")
                    assert len(m.Bn) == n and len(m.W) == v["arcs"]
                    file = folder / f"gs_model/gs_{it}.ply"
                    if file.is_file():
                        rec = PlyData.read(str(file))["vertex"].data
                        assert np.array_equal(rec["snn_threshold"], -m.Bn)
                        assert len(rec) == n
            row.update(
                snapshots=len(h),
                stable_carry=edge_changes,
                cluster_rows=n,
                events=sum(v["n_prompts"] for v in h),
                total_s={
                    k: float(sum(v[k] for v in h))
                    for k in ["sample_s", "learning_s", "update_s"]
                },
            )
            net = Network.load(folder / "network_1000.npz")
        else:
            net = Network.load(folder / "dtu24.npz")
            assert len(np.load(folder / "labels.npy")) == len(net.Bn)
            ids = np.load(folder / "prompts.npz")
            assert (
                len(np.unique(np.r_[ids["test"], ids["calibration"], ids["train"]]))
                == 8192 + 512 + 2048
            )
        rec = json.loads((folder / "trace.json").read_text())
        for x in rec:
            assert x["counts"] == [
                sum(map(len, net.click(x["seed"], h)[0])) for h in range(1, 13)
            ]
        ious = np.array([a["iou"] for a in rec])
        row.update(
            cross={str(k): float(ious[:, 1, k - 1].mean()) for k in [1, 4, 8, 10, 12]},
            same={str(k): float(ious[:, 0, k - 1].mean()) for k in [1, 4, 8, 10, 12]},
        )
        row["network_array_bytes"] = (
            sum(a.nbytes for a in (net.row, net.dst, net.W, net.Bn)) + 8
        )
        row["n"] = len(net.Bn)
        row["arcs"] = len(net.W)
        actual = query(folder, 610, 235, "0023", 8)
        assert (
            actual["seed"] == rec[0]["seed"]
            and actual["activated"] == rec[0]["counts"][7]
        )
        row["example"] = {k: v for k, v in actual.items() if k != "waves"}
        row["max_out"] = int(np.diff(net.row).max())
        assert row["max_out"] <= 12
        print(name, row, flush=True)
        checks[name] = row
    return checks


if __name__ == "__main__":
    result = main(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
