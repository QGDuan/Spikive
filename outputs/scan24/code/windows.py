"""Small, fixed, manual pixel probe. Targets describe two images of the same physical objects."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

from dtu_fit import measure, reachable
from dtu_scene import build, config, inputs, render
from observer import partition
from pulse import Network

HERE = Path(__file__).resolve().parent


def evaluate(folder, models, picks):
    task = json.loads((HERE / "targets.json").read_text())
    rows = []
    for (name, *poly), clicks in zip(task["targets"], task["clicks"]):
        masks = []
        for corners, ids in zip(poly, picks):
            mask = np.zeros(ids.shape, "u1")
            cv2.fillPoly(mask, [np.array(corners, "i4")], 1)
            masks.append(mask.astype(bool))
        for x, y in clicks:
            assert masks[0][y, x], (name, x, y)
            s = int(picks[0][y, x])
            assert s >= 0
            for method, (net, hops) in models.items():
                wave, _ = net.click(s, hops)
                found = np.zeros(len(net.Bn) + 1, bool)
                for step in wave:
                    found[step] = True
                for i, (mask, ids) in enumerate(zip(masks, picks)):
                    pred = found[ids]
                    inter = np.count_nonzero(pred & mask)
                    union = np.count_nonzero(pred | mask)
                    rows.append(
                        dict(
                            target=name,
                            x=x,
                            y=y,
                            seed=s,
                            name=method,
                            view=task["views"][i],
                            n=int(found.sum()),
                            pred_px=int(pred.sum()),
                            mask_px=int(mask.sum()),
                            intersection=inter,
                            iou=inter / union,
                        )
                    )
    (folder / "probe.json").write_text(json.dumps(rows, indent=1))
    table = {}
    for method in models:
        table[method] = {}
        for name in ["macro"] + [x[0] for x in task["targets"]]:
            table[method][name] = [
                float(
                    np.mean(
                        [
                            r["iou"]
                            for r in rows
                            if r["view"] == v
                            and r["name"] == method
                            and (r["target"] == name or name == "macro")
                        ]
                    )
                )
                for v in task["views"]
            ]
        print(method, "mean IoU 23 and 43", np.round(table[method]["macro"], 4))
    (folder / "objects.json").write_text(json.dumps(table, indent=2))
    return table


def main(c, d, j):
    g = dict(np.load(d / "graph.npz"))
    sc = dict(np.load(d / "scene.npz"))
    net = Network.load(d / "dtu24.npz")
    x = sc["f"]
    f = x / np.linalg.norm(x, axis=1, keepdims=True)
    f.setflags(write=False)
    s = np.repeat(np.arange(len(f)), np.diff(net.row))
    dst = net.dst
    assert np.array_equal(
        np.sort(s.astype("i8") * len(f) + dst), np.sort(g["src"] * len(f) + g["dst"])
    )
    h = g["h"][np.lexsort((g["dst"], g["src"]))]
    v = np.einsum("ij,ij->i", f[s], f[dst])
    w = (np.sqrt(h) * (expit(100 * (v - 0.85)) * 2 - 1)).astype("f4")
    fixed = Network(net.row, dst, w, np.full_like(net.Bn, -0.08))
    raw = Network(net.row, dst, w.copy(), fixed.Bn.copy())
    split = np.load(d / "prompts.npz")
    started = time.perf_counter()
    for seed in split["train"]:
        raw.observe(int(seed), f)
    print("direct update seconds", time.perf_counter() - started)
    raw.save(d / "direct_online.npz")
    nt = reachable(raw, split["test"], f, 4)
    scores = measure(raw, split["test"], f, 4, nt)
    (d / "direct_scores.json").write_text(json.dumps(scores, indent=2))
    print(scores)
    build(d)
    y, z = partition(d, net, 4)
    print(z)
    np.save(d / "labels.npy", y)
    (d / "groups.json").write_text(json.dumps(z, indent=2))
    picks = [np.load(d / (n + ".npz"))["ids"] for n in ("0023.png", "0043.png")]
    table = evaluate(
        d,
        {
            "direct": (fixed, 4),
            "direct_online": (raw, 4),
            "GSN": (net, 4),
            "one_hop": (net, 1),
            "eight_hops": (net, 8),
        },
        picks,
    )
    print("GSN by objects", table["GSN"])
    end = c["joint"]["iterations"]
    c["model"] = str((j / f"gs_model/gs_{end}.ply").resolve())
    scene, f, views = inputs(c)
    m = Network.load(j / f"network_{end}.npz")
    assert len(m.Bn) == len(f)
    fn = build(j)
    picks = []
    for view in views:
        if view[0] in ["0000.png", "0023.png", "0043.png"]:
            ids, best, _ = render(fn, scene, view, 1, False)
            np.savez(j / (view[0] + ".npz"), ids=ids, weights=best)
            if view[0] != "0000.png":
                picks.append(ids)
    t = evaluate(j, {"joint": (m, 4), "joint8": (m, 8)}, picks)
    print("joint by objects", t["joint"])


if __name__ == "__main__":
    main(config(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
