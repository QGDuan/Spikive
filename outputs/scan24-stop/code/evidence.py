"""Build fixed evidence and matched graphs. No access to manual labels or eval clicks."""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cuda_check import graph_controls
from pulse import Network
from teacher import VIEWS


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def graphs(folder, prev):
    a = np.load(folder / "scene.npz")
    b = np.load(prev / "scene.npz")
    assert all(np.array_equal(a[k], b[k]) for k in ["f", "xyz"])
    if not (prev / "dtu24.npz").exists():
        src, dst, h = [np.load(prev / "graph.npz")[k] for k in ("src", "dst", "h")]
        idx = np.lexsort((dst, src))
        row = np.cumsum(
            np.r_[0, np.bincount(src, minlength=len(a["f"]))], dtype=np.int32
        )
        template = Network(
            row,
            dst[idx].astype("i4"),
            np.zeros(len(dst), "f4"),
            np.full(len(a["f"]), -0.08, "f4"),
        )
    else:
        template = Network.load(prev / "dtu24.npz")
    ray, knn, f = graph_controls(prev, template)
    return {"ray": ray, "knn": knn}, f


@torch.no_grad()
def collect(folder, masks, prev, root, train=VIEWS):
    start = time.perf_counter()
    root.mkdir(exist_ok=True, parents=True)
    graph, f = graphs(folder, prev)
    print(
        "feature hash raw",
        array_hash(np.load(folder / "scene.npz")["f"]),
        f.shape,
        flush=True,
    )
    src = np.repeat(np.arange(len(f)), np.diff(graph["ray"].row))
    dev = "cuda"
    x = torch.as_tensor(f, device=dev)
    total_idx = torch.as_tensor(np.tile(src, 2), device=dev)
    nbr = torch.as_tensor(
        np.concatenate([g.dst for g in graph.values()]).astype("i8"), device=dev
    )
    # float32 cosine computed once. No feature parameters enter the optimizer.
    raw = (x[total_idx] * x[nbr]).sum(1).clamp(-1, 1)
    sums = torch.zeros((7, len(nbr)), device=dev)
    votes, peaks, loc = [], [], []
    for i in train:
        obs = np.load(folder / f"fr{i}.npz")
        lab = np.load(masks / f"{i:04d}.npz")["labels"]
        lbl = torch.as_tensor(lab[obs["y"], obs["x"]], device=dev)
        pk = torch.as_tensor(obs["peak"], device=dev)
        # Strong visible contributions count once. Near-invisible projections are discounted.
        conf = (pk / 0.10).clamp(0, 1)
        vi = torch.minimum(conf[total_idx], conf[nbr])
        v = torch.as_tensor(obs["f"], device=dev)
        z = (v[total_idx] * v[nbr]).sum(1, dtype=torch.float32).clamp(-1, 1)
        src_l = lbl[total_idx]
        dst_l = lbl[nbr]
        same = src_l == dst_l
        named = (src_l > 0) & (dst_l > 0)
        both = (src_l > 0) | (dst_l > 0)
        sums[0] += vi
        sums[1] += vi * z
        sums[2] += vi * (z < 0.85)
        sums[3] += vi * (same & named)
        sums[4] += vi * (~same & named)
        sums[5] += vi * (~same & ~named)
        sums[6] += vi * (~both)
        votes.append(lbl.cpu().numpy())
        peaks.append(conf.cpu().numpy())
        loc.append(np.stack((obs["x"], obs["y"]), 1).astype("i2"))
    sums = sums.cpu().numpy()
    raw = raw.cpu().numpy()
    np.savez(
        root / "observations.npz",
        labels=np.stack(votes),
        conf=np.stack(peaks),
        locations=np.stack(loc),
        views=train,
    )
    for mode, net in graph.items():
        sl = slice(0, len(src)) if mode == "ray" else slice(len(src), None)
        net.save(root / f"{mode}_base.npz")
        co, cos, below, pos, neg, amb, bg = sums[:, sl]
        dst = net.dst
        xyz = np.load(folder / "scene.npz")["xyz"]
        dist = np.linalg.norm(xyz[src] - xyz[dst], axis=1)
        print(
            mode,
            "quantile",
            {
                key: np.round(np.quantile(v, [0.1, 0.5, 0.9]), 3).tolist()
                for key, v in dict(
                    covis=co,
                    f3=raw[sl],
                    f2=cos / np.maximum(0.01, co),
                    pos=pos,
                    neg=neg,
                    amb=amb,
                    bg=bg,
                    dist=dist,
                ).items()
            },
            flush=True,
        )
        np.savez(
            root / f"{mode}.npz",
            ff=raw[sl],
            co=co,
            mu=cos / np.maximum(0.001, co),
            bad=below / np.maximum(0.001, co),
            same=pos,
            other=neg,
            amb=amb,
            bg=bg,
            dist=dist,
        )
    print("seconds", time.perf_counter() - start)


if __name__ == "__main__":
    collect(*[Path(d) for d in sys.argv[1:]])
