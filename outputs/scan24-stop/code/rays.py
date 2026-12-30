"""Sparse CPU reference for the initial 2DGS surfels. No CUDA or training writes."""

import numpy as np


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


def select_by_source(src, dst, geom, budget):
    order = np.lexsort((dst, -geom, src))
    rank = np.arange(len(src)) - np.repeat(
        np.cumsum(np.bincount(src)) - np.bincount(src), np.bincount(src)
    )
    idx = order[rank < budget]
    return src[idx], dst[idx], geom[idx].astype(np.float32)
