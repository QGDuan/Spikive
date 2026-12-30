"""Sparse CPU reference for the initial 2DGS surfels. No CUDA or training writes."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def sampled_hits(scene, view, stride=12, opacity=0.1, near=0.2):
    """Return depth-ordered valid splats on a subsampled grid of camera rays."""
    R, t = scene["R"][view], scene["t"][view]
    xyz = scene["xyz"] @ R.T + t
    sc = scene["scale"]
    axes = R @ Rotation.from_quat(scene["q"][:, [1, 2, 3, 0]]).as_matrix()
    focal, pp = scene["intr"][:2], scene["intr"][2:]
    wh = scene["wh"]
    offset = stride // 2
    counts = (wh - 1 - offset) // stride + 1
    radius = np.sqrt(2 * np.log(255 * opacity))
    reach = radius * (abs(axes[:, :, :2]) * sc[:, None, :]).sum(2)
    den = np.maximum(near, xyz[:, 2:] + reach[:, 2:])
    low = np.maximum(near, xyz[:, 2:] - reach[:, 2:])
    pmin, pmax = xyz[:, :2] - reach[:, :2], xyz[:, :2] + reach[:, :2]
    # Conservative projected extents and a margin for the screen-space low-pass branch.
    bmin = pp + focal * np.minimum(pmin / den, pmin / low) - 2.0
    bmax = pp + focal * np.maximum(pmax / den, pmax / low) + 2.0
    first = np.clip(np.ceil((bmin - offset) / stride).astype(int), 0, counts)
    last = np.clip(np.floor((bmax - offset) / stride).astype(int) + 1, 0, counts)
    size = (last - first).prod(1)
    selected = np.flatnonzero((size > 0) & (xyz[:, 2] > near))
    hits = []
    for block in np.array_split(selected, max(1, len(selected) // 128)):
        ids = np.repeat(block, size[block])
        local = np.arange(len(ids)) - np.repeat(
            np.cumsum(size[block]) - size[block], size[block]
        )
        row, col = np.divmod(local, (last - first)[ids, 0])
        u, v = (first[ids] + np.stack([col, row], axis=1)).T
        uv = offset + stride * np.stack([u, v], axis=1)
        rays = np.column_stack(((uv - pp) / focal, np.ones(len(ids))))
        normal = axes[ids, :, 2]
        denom = (rays * normal).sum(1)
        depth = np.divide(
            (xyz[ids] * normal).sum(1),
            denom,
            out=np.zeros(len(ids)),
            where=abs(denom) > 1e-10,
        )
        delta = rays * depth[:, None] - xyz[ids]
        st = np.einsum("ij,ijk->ik", delta, axes[ids, :, :2]) / sc[ids]
        proj = pp + focal * xyz[ids, :2] / xyz[ids, 2:]
        rho = np.minimum((st * st).sum(1), 2 * ((uv - proj) ** 2).sum(1))
        good = (depth >= near) & (rho <= radius**2)
        hits.append(
            ((u + v * counts[0])[good], ids[good], opacity * np.exp(-0.5 * rho[good]))
        )
    pix, ids, a = [np.concatenate(x) for x in zip(*hits)]
    order = np.lexsort((ids, xyz[ids, 2], pix))
    pix, ids, a = pix[order], ids[order], a[order]
    if len(pix):
        logT = np.log1p(-a).cumsum()
        starts = np.r_[0, np.flatnonzero(np.diff(pix)) + 1]
        base = np.r_[0.0, logT][starts]
        keep = logT - np.repeat(base, np.diff(np.r_[starts, len(pix)])) >= np.log(
            1.0e-4
        )
        pix, ids, a = pix[keep], ids[keep], a[keep]
    return pix, ids, a


def merge(key, weight):
    if not len(key):
        return key, weight
    order = np.argsort(key)
    k = key[order]
    start = np.r_[0, 1 + np.flatnonzero(k[1:] != k[:-1])]
    return k[start], np.maximum.reduceat(weight[order], start)


def pairs(pix, ids, a, n, span=4):
    """At most span predecessors per hit. The intervening product excludes both ends."""
    if span < 1:
        raise ValueError("span must be positive")
    product = np.ones(len(a))
    keys, values = [], []
    for gap in range(1, min(span + 1, len(pix))):
        prev = np.flatnonzero(pix[gap:] == pix[:-gap])
        curr = prev + gap
        j, i = ids[prev], ids[curr]
        keys.append(np.minimum(j, i) * n + np.maximum(j, i))
        values.append(a[prev] * a[curr] * product[prev])
        product[prev] *= 1 - a[curr]
    if not keys:
        return np.array([], dtype=np.int64), np.array([], dtype=float)
    return merge(np.concatenate(keys), np.concatenate(values))


def graph(scene, stride=12, span=4, budget=12):
    """Propose both directions before applying a per-sender capacity constraint."""
    n = len(scene["xyz"])
    views = []
    for view in range(len(scene["R"])):
        pix, ids, a = sampled_hits(scene, view, stride)
        key, g = pairs(pix, ids, a, n, span)
        print("view", view, "hits", len(pix), "distinct pairs", len(key), flush=True)
        views.append((key, g))
    key, g = merge(*(np.concatenate(x) for x in zip(*views)))
    s, d = np.divmod(key, n)
    src, dst = np.r_[s, d], np.r_[d, s]
    # The project's initial opacity is .1. This fixed scale is specific to this smoke test.
    geom = np.sqrt(np.clip(np.r_[g, g] / 0.01, 0.0, 1.0))
    ok = (src != dst) & (
        np.linalg.norm(scene["xyz"][src] - scene["xyz"][dst], axis=1) > 1.0e-8
    )
    src, dst, geom = src[ok], dst[ok], geom[ok]
    return select_by_source(src, dst, geom, budget)


def select_by_source(src, dst, geom, budget):
    order = np.lexsort((dst, -geom, src))
    rank = np.arange(len(src)) - np.repeat(
        np.cumsum(np.bincount(src)) - np.bincount(src), np.bincount(src)
    )
    idx = order[rank < budget]
    return src[idx], dst[idx], geom[idx].astype(np.float32)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    scene = dict(np.load(folder / "scene.npz"))
    s, d, g = graph(scene, budget=96)
    np.savez(folder / "wide.npz", src=s, dst=d, g=g)
    s, d, g = select_by_source(s, d, g, 12)
    np.savez(folder / "graph.npz", src=s, dst=d, g=g)
    f = scene["f"] / np.linalg.norm(scene["f"], axis=1, keepdims=True)
    sim = (f[s] * f[d]).sum(1)
    print("nodes, senders, arcs", len(f), len(np.unique(s)), len(s))
    print(
        "g, cosine quantiles",
        np.quantile(g, [0, 0.1, 0.5, 0.9, 1]),
        np.quantile(sim, [0, 0.1, 0.5, 0.9, 1]),
    )
    print("cos >= .85", np.mean(sim >= 0.85))
