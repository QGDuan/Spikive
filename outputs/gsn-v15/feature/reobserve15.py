"""Post-training counterfactual only. Never modifies the PLY, first-pass
features, stimulation, or synapses. No query, mask, or assessment image input.
"""

from data15 import V, Z, dump, meta, ply, sha
from lift15 import pull
from pathlib import Path
import numpy as np
import os
import json
import torch

base = Path(os.environ["FBASE"])


def angle(a, b, mask):
    valid = mask & np.any(a != 0, axis=1) & np.any(b != 0, axis=1)
    cos = (a[valid] * b[valid]).sum(1)
    return len(cos), float(cos.mean()), float(np.median(cos))


def counter(sc, t, d, f, views):
    torch.set_num_threads(1)
    path = Z / f"ply/{sc}/{t}.ply"
    pm = meta(path)
    checks = json.loads((Z / f"metrics/{sc}_{t}_lift.json").read_text())
    assert sorted(checks["views"]) == sorted(views)
    assert sha(f) == checks["frozen"] == pm["feature_sha"]
    from rays15 import observations

    args = observations(sc, t)
    assert {k: sha(v) for k, v in args.items()} == checks["sha"]
    assert args["views"].tolist() == checks["views"]
    parent = np.load(path.with_suffix(".parent.npy"))
    assert sha(parent) == pm["parent_sha"]
    n = checks["n0"]
    old = np.ones(len(f), bool)
    old[n:] = False
    old[parent[n:]] = False
    assert np.array_equal(parent[:n], np.arange(n)) and (~old).sum() == checks["siblings"]
    field, hashes = pull(base / f"grids32/{t}/{sc}", **args)
    assert {str(k): v for k, v in hashes.items()} == checks["inputs"]
    observed = np.any(field != 0, 1)
    updated = observed & old
    assert np.allclose(field[~old & observed], f[~old & observed], atol=1e-6, rtol=0.0)
    result = f.copy()
    result[updated] = field[updated]
    assert np.array_equal(result[~observed], f[~observed]) and np.array_equal(result[~old], f[~old])
    nmatch, m, med = angle(f, result, updated)
    _, x = ply(V / f"ply/{sc}/{t}.ply")
    assert np.array_equal(x[:, 61:93][old[:n]], f[old])
    known = updated & np.any(f != 0, 1)
    ids = np.nonzero(known)[0]
    shift = np.linalg.norm(d[ids, :3] - x[ids, :3], axis=1) / np.exp(x[ids, 55:57].mean(1))
    sim = (f[ids] * result[ids]).sum(1)
    order = shift.argsort()
    lo, _, _, hi = np.array_split(order, 4)
    row = dict(
        scene=sc,
        teacher=t,
        n=len(f),
        unmodified_siblings=int((~old).sum()),
        old=int(old.sum()),
        observed=int(updated.sum()),
        newly_valid=int(updated.sum() - nmatch),
        n_overlap=nmatch,
        old_to_reobs=m,
        median_similarity=med,
        shift_median=float(np.median(shift)),
        low_shift_cos=float(sim[lo].mean()),
        high_shift_cos=float(sim[hi].mean()),
        preserved_unseen=int((~observed & old).sum()),
        frozen_sha=sha(f),
        temporary_sha=sha(result),
    )
    dump(Path(__file__).resolve().parent / f"metrics/reobserve/{sc}_{t}.csv", [row])
    return result


if __name__ == "__main__":
    import sys
    from data15 import cameras

    sc, t = sys.argv[1:3]
    _, d = ply(Z / f"ply/{sc}/{t}.ply")
    x = counter(sc, t, d, d[:, 61:93], cameras(sc)[4])
    print(sc, t, x.shape, sha(x))
