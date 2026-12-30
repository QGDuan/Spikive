"""Sweep the time horizon at fixed parameters. Macro IoU averages the same 30 probes."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

from pulse import Network


def run(folder, trained, models):
    task = json.loads(Path(__file__).with_name("targets.json").read_text())
    maps = [np.load(folder / (view + ".npz"))["ids"] for view in task["views"]]
    samples = []
    for (obj, *corners), clicks in zip(task["targets"], task["clicks"]):
        label = []
        for ids, pts in zip(maps, corners):
            mask = np.zeros(ids.shape, "u1")
            cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1)
            total = np.bincount(ids[ids >= 0], minlength=len(trained.Bn))
            pos = np.bincount(ids[(ids >= 0) & (mask > 0)], minlength=len(trained.Bn))
            label.append((total, pos, mask.sum()))
        for x, y in clicks:
            samples.append((obj, int(maps[0][y, x]), label))
    result = {}
    for method, net in models.items():
        by = []
        for obj, s, truth in samples:
            wave, _ = net.click(s, 12)
            vals = []
            for count, good, all_pos in truth:
                k = np.pad([len(z) for z in wave], (0, 13 - len(wave))).cumsum()
                ids = sum(wave, [])
                hits = good[ids].cumsum()[k - 1]
                pred = count[ids].cumsum()[k - 1]
                vals.append(hits / (pred + all_pos - hits))
            by.append(vals)
        total = np.array(by)
        result[method] = {
            "macro": total.mean(0).tolist(),
            "targets": {
                row[0]: total[i * 5 : i * 5 + 5].mean(0).tolist()
                for i, row in enumerate(task["targets"])
            },
        }
        print(
            method,
            "view43 IoU 1, 4, 6, 8, 10, 12",
            np.round(total.mean(0)[1][[1, 4, 6, 8, 10, 12]], 4),
        )
    (folder / "hops.json").write_text(json.dumps(result, indent=2))


def main(d, j):
    net = Network.load(d / "dtu24.npz")
    raw = Network.load(d / "direct_online.npz")
    joint = Network.load(j / "network_1000.npz")
    sc = np.load(d / "scene.npz")
    f = sc["f"]
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    g = np.load(d / "graph.npz")
    s = np.repeat(np.arange(len(f)), np.diff(net.row))
    h = g["h"][np.lexsort((g["dst"], g["src"]))]
    v = np.einsum("ij,ij->i", f[s], f[net.dst])
    w = (np.sqrt(h) * (expit(100 * (v - 0.85)) * 2 - 1)).astype("f4")
    direct = Network(net.row, net.dst, w, np.full_like(net.Bn, -0.08))
    run(
        d,
        net,
        {
            "GSN": net,
            "direct": direct,
            "direct_online": raw,
            "no_memory": Network(net.row, net.dst, net.W, net.Bn, 0.0),
        },
    )
    run(j, joint, {"joint": joint})
    test = np.load(d / "prompts.npz")["test"]
    stats = {}
    for hop in (4, 8, 12):
        sample = []
        for s in test:
            t = time.perf_counter_ns()
            sets, r = net.click(int(s), hop)
            dt = (time.perf_counter_ns() - t) / 1e6
            nodes = sum(sets[1:], [])
            tp = int((f[nodes] @ f[s] >= 0.85).sum())
            sample.append((len(nodes) + 1, r, dt, tp))
        st = np.array(sample)
        stats[hop] = dict(
            quantiles=np.quantile(st[:, :3], [0.5, 0.95], axis=0).tolist(),
            precision=float(st[:, 3].sum() / (st[:, 0] - 1).sum()),
        )
        print(hop, stats[hop], flush=True)
    (d / "speed.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
