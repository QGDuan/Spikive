"""Two independent view pairs. Same evaluation masks for every method."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from cuda_check import from_ply, mkcam
from dtu_scene import config, inputs
from native import Fast
from pulse import Network

HERE = Path(__file__).resolve().parent


def polygons(split, view):
    task = json.loads((HERE / "panes.json").read_text())
    return np.array(task[split][str(view)], dtype="i4").reshape(-1, 4, 2)


def taskset(split, src, dest, maps):
    pos = json.loads((HERE / "panes.json").read_text())["positions"]
    ids = np.load(maps / f"pick{src}.npz")["ids"]
    h, w = np.load(maps / f"pick{dest}.npz")["ids"].shape
    a = polygons(split, src)
    b = polygons(split, dest)
    label = np.zeros((h, w), "i4")
    queries = []
    for idx, (p, z) in enumerate(zip(a, b), 1):
        cv2.fillPoly(label, [z], idx)
        for loc, (u, v) in enumerate(pos):
            x, y = np.rint(
                (p[0] * (1 - u) + p[1] * u) * (1 - v) + (p[3] * (1 - u) + p[2] * u) * v
            ).astype(int)
            s = int(ids[y, x])
            assert s >= 0 and cv2.pointPolygonTest(p, (int(x), int(y)), False) > 0
            queries.append(
                dict(
                    src=src,
                    view=dest,
                    window=idx,
                    point=loc,
                    x=int(x),
                    y=int(y),
                    seed=s,
                )
            )
    return queries, label


def describe(queries, scores):
    a = {
        k: np.array([s[k] for s in scores])
        for k in scores[0]
        if k not in ("name", "view")
    }
    return {
        "n": len(queries),
        "IoU": float(a["iou"].mean()),
        "recall": float(a["recall"].mean()),
        "precision": float(a["precision"].mean()),
        "leaks": int(np.sum(a["other_px"] > 0)),
        "leaks01": int(np.sum(a["max_other"] >= 0.01)),
        "leaks10": int(np.sum(a["max_other"] >= 0.1)),
        "clean50": int(np.sum((a["other_px"] == 0) & (a["iou"] >= 0.50))),
        "clean75": int(np.sum((a["other_px"] == 0) & (a["iou"] >= 0.75))),
        "mean_max_other": float(a["max_other"].mean()),
        "singleton": int(np.sum(a["count"] == 1)),
        "median_n": float(np.median(a["count"])),
        "median_t": float(np.median(a["depth"])),
        "p95_t": float(np.quantile(a["depth"], 0.95)),
        "max_t": int(np.max(a["depth"])),
    }


def scores(pred, label, idx):
    overlap = np.bincount(label[pred], minlength=label.max() + 1)
    area = np.bincount(label.ravel())
    tp = int(overlap[idx])
    total = int(pred.sum())
    union = int(area[idx] + total - tp)
    overlap[[0, idx]] = 0
    return dict(
        iou=tp / union,
        precision=tp / max(total, 1),
        recall=tp / int(area[idx]),
        other_px=int(overlap.sum()),
        max_other=float((overlap[1:] / area[1:]).max()),
        target_px=int(area[idx]),
        selected_px=total,
        hit_px=tp,
    )


class Judge:
    def __init__(self, root, src, dst, split="val"):
        self.src = src
        self.dst = dst
        self.q, self.labels = taskset(split, src, dst, root)
        self.cam = None
        self.pick = np.load(root / f"pick{dst}.npz")["ids"]

    def setup(self):
        c = self.cfg if hasattr(self, "cfg") else config(HERE / "dtu24.json")
        _, _, views = inputs(c)
        from core.renderer import render

        self.draw = render
        self.m = from_ply(c["workspace"] / c["model"], 3)
        self.cam = mkcam(
            c["workspace"], next(v for v in views if int(Path(v[0]).stem) == self.dst)
        )
        self.pipe = SimpleNamespace(
            compute_cov3D_python=False, depth_ratio=0.0, debug=False
        )
        self.bg = torch.zeros(3, device="cuda")

    @torch.no_grad()
    def check(self, net, hops=None, quick=False, history=None, save=None, decoder=None):
        if not quick and self.cam is None:
            self.setup()
        n = len(net.Bn)
        front = Fast(net) if decoder is None else decoder
        rows = []
        masks = []
        for start in range(0, len(self.q), 3):
            batch = self.q[start : start + 3]
            colors = np.zeros((n + 1, 3), "f4")
            stats = []
            for ch, q in enumerate(batch):
                if q["seed"] < 0:
                    ids, ends, reads = np.empty(0, "i4"), [0], 0
                else:
                    ids, ends, reads = front.click(q["seed"], hops)
                colors[ids, ch] = 1.0
                stats.append(
                    {**q, "count": len(ids), "depth": len(ends) - 1, "reads": reads}
                )
                if history is not None:
                    history.append((q["seed"], ids, ends))
            if quick:
                pred = colors[self.pick].transpose(2, 0, 1) > 0.5
            else:
                col = torch.as_tensor(colors[:-1], device="cuda")
                pred = (
                    self.draw(self.cam, self.m, self.pipe, self.bg, override_color=col)[
                        "render"
                    ]
                    .cpu()
                    .numpy()
                    >= 0.5
                )
            for r, mask in zip(stats, pred):
                rows.append(r | scores(mask, self.labels, r["window"]))
                if save is not None:
                    masks.append(np.packbits(mask, axis=1))
        if save is not None:
            np.savez_compressed(save, bits=np.stack(masks), width=self.labels.shape[1])
        return describe(self.q, rows), rows


if __name__ == "__main__":
    a = Judge(Path("obs"), 23, 43)
    for kind in ["knn", "ray"]:
        m = Network.load(Path("data") / f"{kind}_base.npz")
        for hop in [8, 16, 32, None]:
            d, r = a.check(m, hop)
            print(kind, hop, d, flush=True)
