"""Post hoc diagnostics on fixed historical and newly committed positions.
All compared modalities use exactly the same visible pixels. No score fit.
"""

import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from common15 import TEACHERS, expand, queries, savecsv, sha, truth
from grid7 import plan, sample
from frozen15 import basis, dst, here, scenes, unit
from refine8 import resize

cv2.setNumThreads(1)
torch.set_num_threads(2)
M = here / "metrics"


def select(x, rng, n=2048):
    pix = np.flatnonzero(x)
    return pix if len(pix) <= n else rng.choice(pix, n, replace=False)


def paired_edge(gt, rng):
    # One true object pixel immediately next to one background pixel,
    # including diagonal-corner exclusions by 4-connectivity.
    pairs = []
    for dim, step in [(0, gt.shape[1]), (1, 1)]:
        changes = np.diff(gt, axis=dim)
        y, x = np.nonzero(changes)
        p = y * gt.shape[1] + x
        a = np.where(gt[y, x], p, p + step)
        b = np.where(gt[y, x], p + step, p)
        pairs.append(np.c_[a, b])
    ab = np.concatenate(pairs, 0)
    if len(ab) > 2048:
        ab = ab[rng.choice(len(ab), 2048, replace=False)]
    return ab[:, 0], ab[:, 1]


def split_pixels(sc, idx, v):
    gt = truth(sc, idx, v)
    thickness = max(1, round(0.02 * np.hypot(*gt.shape)))
    assert gt.any() and not gt.all()

    def edge(m):
        return m & ~cv2.erode(
            m.astype("u1"),
            np.ones((3, 3), "u1"),
            iterations=thickness,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=1,
        ).astype(bool)

    seed = int(sha(f"feature15|{sc}|{idx}|{v}".encode())[:16], 16)
    rng = np.random.default_rng(seed)
    inside, outside = paired_edge(gt, rng)
    assert np.all(gt.flat[inside]) and not np.any(gt.flat[outside])
    a = [
        select(gt, rng),
        select(~gt, rng),
        select(edge(gt), rng),
        select(edge(~gt), rng),
        inside,
        outside,
    ]
    assert all(len(x) > 0 for x in a)
    return gt.shape, a


def coordinates(sc):
    q = queries(sc)
    allq = list(expand(q))
    maps = {}
    for v in plan[sc]["test"]:
        positions = []
        chunks = {}
        for k in sorted({r["idx"] for r in allq if r["view"] == v}):
            hw, p = split_pixels(sc, k, v)
            chunks[k] = p
            positions += p
        prompts = {r["q"]: r["y"] * hw[1] + r["x"] for r in q if r["src"] == v}
        positions.append(np.array(list(prompts.values()), dtype=np.int64))
        idx = np.unique(np.concatenate(positions))
        y, x = np.divmod(idx, hw[1])
        xy = np.c_[x, y].astype("f4")
        chunks = {k: [np.searchsorted(idx, x) for x in vv] for k, vv in chunks.items()}
        prompts = {k: int(np.searchsorted(idx, x)) for k, x in prompts.items()}
        maps[v] = dict(hw=hw, idx=idx, xy=xy, chunks=chunks, prompts=prompts, digest=sha(idx))
    assert set(maps) == set(r["view"] for r in allq)
    return maps, allq


def norm(a):
    return F.normalize(a, dim=1)


def lookup(grid, v):
    x = sample(grid, np.array(v["hw"]), v["xy"])
    return norm(x)


def features2d(t, sc, maps):
    mu, W = basis(t, sc)
    collection = {"encoder": {}, "field2d": {}}
    for v, o in maps.items():
        with np.load(dst / f"held/{t}/{sc}/{v}.npz") as z:
            assert tuple(z["hw"]) == tuple(o["hw"]) and int(z["view"]) == v
            grid = torch.from_numpy(z["grid"])
            f = torch.from_numpy(z["native"].astype("f4"))
            if t.startswith("sam"):
                g = torch.from_numpy(z["encoder"].astype("f4"))
                collection["encoder"][v] = lookup(g, o)
                if t == "sam2":
                    collection.setdefault("native", {})[v] = lookup(f, o)
                    raw = torch.cat((unit(f), resize(unit(g), f.shape[1:])), dim=0)
                    collection.setdefault("joint", {})[v] = lookup(raw, o)
            else:
                collection["encoder"][v] = lookup(f, o)
                if t == "dinov3":
                    projected = unit((W @ (unit(f).flatten(1) - mu[:, None])).reshape(32, *f.shape[1:]))
                    collection.setdefault("pca", {})[v] = lookup(projected, o)
            collection["field2d"][v] = lookup(grid, o)
    return collection


def auc(a, b):
    ys = np.sort(b)
    return float(
        np.mean(np.searchsorted(ys, a, "left") + np.searchsorted(ys, a, "right")) / (2 * len(ys))
    )


def pairacc(a, b):
    return float(((a > b).mean() + 0.5 * (a == b).mean()))


def channel_scores(t, sc, maps, rows, collection, ref, queries_override=None):
    out = []
    for label, grids in collection.items():
        assert grids.keys() == ref.keys() == maps.keys()
        for view in maps:
            # Rowwise dot products formed in batches so aligned prompts do
            # not need separate image passes.
            slice_rows = [r for r in rows if r["view"] == view]
            send = grids if queries_override is None else queries_override
            q = torch.stack([send[r["src"]][maps[r["src"]]["prompts"][r["q"]]] for r in slice_rows])
            values = grids[view]
            assert len(values) == len(maps[view]["idx"]) and torch.isfinite(values).all()
            sim = (q @ values.T).numpy()
            cos = (
                (values * ref[view]).sum(1).numpy()
                if q.shape[1] == 32 and label not in ("native", "pca")
                else None
            )
            valid = (values.norm(dim=1) > 0.5).numpy()
            for j, (s, r) in enumerate(zip(sim, slice_rows, strict=True)):
                a, b, c, d, e, f = maps[view]["chunks"][r["idx"]]
                margin = s[e] - s[f]
                out.append(
                    dict(
                        **r,
                        teacher=t,
                        mode=label,
                        channels=values.shape[1],
                        auc=auc(s[a], s[b]),
                        boundary=auc(s[c], s[d]),
                        adjacent=pairacc(s[e], s[f]),
                        margin=float(np.mean(margin)),
                        ties=float((margin == 0).mean()),
                        coverage=float(np.mean(valid[a])),
                        seed_valid=int(q[j].norm() > 0.5),
                        cosine=float(np.mean(cos[a])) if cos is not None else "",
                        cos_boundary=float(np.mean(cos[c])) if cos is not None else "",
                    )
                )
    return out


def receipt(sc, maps):
    out = []
    for v, o in maps.items():
        for idx, parts in o["chunks"].items():
            out.append(
                dict(
                    scene=sc,
                    view=v,
                    idx=idx,
                    pixels=len(o["idx"]),
                    digest=o["digest"],
                    sampling_hash=sha(np.concatenate(parts)),
                    positive=len(parts[0]),
                    negative=len(parts[1]),
                    inner=len(parts[2]),
                    outer=len(parts[3]),
                    paired=len(parts[4]),
                )
            )
    return out


@torch.inference_mode()
def probe2d():
    st = time.monotonic()
    samples = []
    for sc in scenes:
        maps, q = coordinates(sc)
        samples += receipt(sc, maps)
        for t in TEACHERS:
            c = features2d(t, sc, maps)
            a = channel_scores(t, sc, maps, q, c, c["field2d"])
            savecsv(M / f"grids/{sc}_{t}.csv", a)
            print(
                sc,
                t,
                len(q),
                sum(len(x["idx"]) for x in maps.values()),
                len(a),
                round(time.monotonic() - st, 1),
                flush=True,
            )
            del a, c
    savecsv(M / "probe_pixels.csv", samples)


if __name__ == "__main__":
    probe2d()
