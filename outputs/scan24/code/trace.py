"""Trace full CUDA masks using the original renderer. No network training."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from cuda_check import from_ply, mkcam
from dtu_scene import build, config, inputs
from dtu_scene import render as project
from pulse import Network


@torch.no_grad()
def traces(c, folder, offline=False):
    task = json.loads(Path(__file__).with_name("targets.json").read_text())
    if offline:
        path = c["workspace"] / c["model"]
        net = Network.load(folder / "dtu24.npz")
    else:
        path = (folder / "gs_model/gs_1000.ply").resolve()
        net = Network.load(folder / "network_1000.npz")
    scene, _, views = inputs(dict(c, model=str(path)))
    views = [v for v in views if v[0] in task["views"]]
    from core.renderer import render

    m = from_ply(path, 3 if offline else 1)
    fn = build(folder)
    cams = [mkcam(c["workspace"], v) for v in views]
    pics = []
    for v in views:
        data = folder / (v[0] + ".npz")
        if not data.exists():
            ids, weights, _ = project(fn, scene, v, 1, False)
            np.savez(data, ids=ids, weights=weights)
        pics.append(np.load(data)["ids"])
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
    trace = {}
    results = []
    for i, ((obj, *corners), clicks) in enumerate(zip(task["targets"], task["clicks"])):
        masks = []
        for a, ids in zip(corners, pics):
            mask = np.zeros(ids.shape, "u1")
            cv2.fillPoly(mask, [np.array(a, dtype=np.int32)], 1)
            masks.append(mask.astype(bool))
        for q, (x, y) in enumerate(clicks):
            seed = int(pics[0][y, x])
            wave, _ = net.click(seed, 12)
            tick = np.full(len(net.Bn), 255, "u1")
            for t, w in enumerate(wave):
                tick[w] = t
            mark = torch.as_tensor(tick, device="cuda")
            cnt = [int((tick <= t).sum()) for t in range(1, 13)]
            metric = []
            for j, cam in enumerate(cams):
                first = np.zeros(masks[j].shape, "u1")
                for t in (1, 4, 7, 10):
                    colors = (
                        mark[:, None] <= torch.arange(t, t + 3, device="cuda")[None, :]
                    ).float()
                    sel = (
                        render(cam, m, pipe, bg, override_color=colors)["render"]
                        .cpu()
                        .numpy()
                        >= 0.5
                    )
                    for t0, pred in enumerate(sel):
                        first[(first == 0) & pred] = t + t0
                truth = masks[j]
                scores = []
                for t in range(1, 13):
                    sel = (first > 0) & (first <= t)
                    scores.append(float((sel & truth).sum() / (sel | truth).sum()))
                metric.append(scores)
                if q == 0:
                    trace[f"{i}_{j}"] = first
            results.append(
                dict(target=obj, seed=seed, xy=[x, y], counts=cnt, iou=metric)
            )
        print(obj, "done", flush=True)
    np.savez_compressed(folder / "trace.npz", **trace)
    (folder / "trace.json").write_text(json.dumps(results))
    values = np.array([r["iou"] for r in results])
    print(folder, "mean IoU 4,8,12", values.mean(0)[:, [3, 7, 11]], flush=True)
    if (folder / "cuda.json").exists():
        ref = json.loads((folder / "cuda.json").read_text())["ious"]
        for k in (4, 8, 12):
            assert np.allclose(
                values[:, :, k - 1],
                np.array(ref[("GSN" if offline else "joint") + str(k)]).T,
            )


if __name__ == "__main__":
    traces(config(sys.argv[1]), Path(sys.argv[2]), "--offline" in sys.argv)
