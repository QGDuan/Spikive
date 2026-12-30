"""Read-only CPU audit of the view table, independent of evaluation prompts and masks.

Run from the original workspace with “python code/check_theory.py” in the
gsn-rbf-pulse directory. Prints JSON. Only NumPy and the neighboring source
directories and caches are needed. The sampling unit is a source Gaussian,
not a uniformly sampled edge or a clicked object.
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parent / "gsn-lab"
OLD = ROOT.parent / "gsn-interactive"
SH = ROOT.parent / "gsn-synapse"
RUN = ROOT.parents[1] / "work/interactive/scenes"
sys.path[:0] = [str(LAB / "code"), str(OLD / "code")]
sys.dont_write_bytecode = True
from context import Context
from regions import PAIRS
from rbf_engine import lossless_pairs


def check_coding():
    """Exercise real-valued decisions on float32 inputs, with pairs summed in float64."""
    count, width = 1024, 24
    rng = np.random.default_rng(97)
    w = rng.uniform(.34, .955, size=(count, width)).astype("f4")
    w[:, :8] = [np.float32(1 / 3), .5, np.nextafter(np.float32(.5), np.float32(0)),
                np.nextafter(np.float32(.5), np.float32(1)), .375, .625, .99999994, 1.]
    # Construct cancellable pairs with exactly representable binary fractions.
    w[:, 8] = rng.integers(0, 256, size=count) / 2048 + .5
    w[:, 9] = 1 - w[:, 8]
    dst = np.repeat(np.arange(count), width)
    order = rng.permutation(len(dst))
    packed = np.empty(len(dst), "u4")
    packed[order] = lossless_pairs(dst[order], w.ravel()[order])
    packed = packed.reshape(w.shape)
    assert (packed >= 1365).all()
    assert np.array_equal(packed >= 4095, w >= 1)
    a, b = np.triu_indices(width, k=1)
    cells = w.astype("f8")
    score = cells[:, a] + cells[:, b]
    predicted = packed[:, a] + packed[:, b] >= 4095
    assert np.array_equal(predicted, score >= 1.)
    return dict(singles=w.size, pairs=score.size, ties=(score == 1).sum(),
                minimum_code=packed.min(), mismatches=(predicted != (score >= 1)).sum())


def votes(table, source, target):
    """Vectorize Context.votes on (i,j) pairs without an N-by-N matrix."""
    yes = np.zeros(len(source), "i4")
    total = np.zeros_like(yes)
    for quality, code, bits, loc, visibility in table.tables:
        token = code[loc[source]].astype("i4")
        bit = np.maximum(token - 1, 0)
        member = (bits[loc[target], bit // 8] >> (7 - bit % 8)) & 1
        assert quality[0] == 0
        weight = np.minimum(visibility[source], visibility[target]).astype("i4") * quality[token]
        yes += member * weight
        total += weight
    return (yes >= 13770) & (100 * yes >= 53 * total), yes, total


def triples(scene, table):
    with np.load(RUN / scene / "data/ray_base.npz") as graph:
        row, dst = graph["row"], graph["dst"]
    degree = np.diff(row)
    assert len(degree) == table.n
    rng = np.random.default_rng(97)

    def hop(src):
        return dst[row[src] + (rng.random(len(src)) * degree[src]).astype(int)]

    i = np.flatnonzero(degree)
    j = hop(i)
    valid = (degree[j] > 0) & (i != j)
    i, j = i[valid], j[valid]
    k = hop(j)
    valid = (k != i) & (k != j)
    i, j, k = i[valid], j[valid], k[valid]

    ij, a, w = votes(table, i, j)
    jk, b, x = votes(table, j, k)
    ik, c, y = votes(table, i, k)
    ji = votes(table, j, i)[0]
    chain = ij & jk
    fail = chain & ~ik
    supported = fail & (y >= 13770)
    counts = dict(n=table.n, distinct=len(i), both_pass=chain.sum(), direct_fail=fail.sum(),
                  supported_fail=supported.sum(), first_pass=ij.sum(), reverse_fail=(ij & ~ji).sum())
    example = {}
    if supported.any():
        t = np.flatnonzero(supported)[0]
        for p, q, u, v in [(i, j, a, w), (j, k, b, x), (i, k, c, y)]:
            # Check the sparse implementation against the original full lookup.
            pos, mass, _ = table.votes(p[t])
            assert (pos[q[t]], mass[q[t]]) == (u[t], v[t])
        example = dict(ids=[i[t], j[t], k[t]], ij=[a[t], w[t]], jk=[b[t], x[t]], ik=[c[t], y[t]])
        pos, mass, _ = table.votes(k[t])
        example["ki"] = [pos[i[t]], mass[i[t]]]
    return counts, example


def out_of_range(scene, table, radius):
    """Look for the first accepted pair beyond 1.65 rho in held-out receivers."""
    n = table.n
    train = np.random.default_rng(97).choice(n, 8192, replace=False)
    unused = np.setdiff1d(np.arange(n), train)
    receivers = np.sort(np.random.default_rng(79).choice(unused, 8192, replace=False))
    with np.load(OLD / "models" / f"{scene}.npz") as z:
        xyz = z["xyz"]
    for i in range(min(40, n)):
        if radius[i] <= 1e-8:
            continue
        yes, pos, mass, _ = table.predict(i)
        distance = np.linalg.norm(xyz[receivers] - xyz[i], axis=1)
        ix = np.flatnonzero(yes[receivers] & (distance > 1.65 * radius[i]))
        if len(ix):
            j = receivers[ix[0]]
            return dict(i=i, j=j, distance=distance[ix[0]].item(), rho=radius[i].item(),
                        ratio=float(distance[ix[0]] / radius[i]), yes=pos[j], total=mass[j])
    return None


def agreement(samples):
    """Micro IoU pools all pair counts. Macro IoU skips sources without teacher positives."""
    p, target, tp, union, _, tp_iso, union_iso, _ = np.concatenate(samples).T
    out = {}
    for key, mask in [
        ("all", p >= 0), ("0-2", p < 3), ("3-15", (p >= 3) & (p < 16)),
        ("16-127", (p >= 16) & (p < 128)), ("128+", p >= 128)
    ]:
        m = mask & (target > 0)
        item = out[key] = dict(sources=mask.sum(), nonempty=m.sum(), teacher_pairs=target[mask].sum())
        for method, hit, size in [("directional", tp, union), ("isotropic", tp_iso, union_iso)]:
            item[method] = dict(micro=hit[mask].sum() / max(1, size[mask].sum()),
                                macro=float(np.mean(hit[m] / size[m])) if m.any() else None,
                                no_hit=int((hit[m] == 0).sum()))
    return out


def main():
    manifest = json.loads((LAB / "tokens/manifest.json").read_text())
    variants = {"holdout": [], "split": [], "test": []}
    shells = []
    scenes = {}
    for sc, meta in manifest.items():
        table = Context(sc)
        assert table.n == meta["n"]
        evaluation = set(PAIRS.get(sc, [23, 43, 1, 14] if sc == "scan97" else [23, 43]))
        with np.load(RUN / sc / "data/observations.npz") as data:
            views = set(data["views"].tolist())
        counts, example = triples(sc, table)
        with np.load(ROOT / "models" / f"{sc}_field.npz") as model:
            rho, p = model["r"].ravel(), model["p"].ravel()
        scenes[sc] = dict(table_overlap=sorted(evaluation.intersection(meta["views"])),
                          local_overlap=sorted(evaluation & views), triples=counts,
                          example=example, outside=out_of_range(sc, table, rho))
        for tag, samples in variants.items():
            z = np.load(ROOT / "metrics" / f"{sc}_{tag}.npy")
            assert z.shape == (table.n, 7)
            if tag == "split":
                with np.load(ROOT / "models" / f"{sc}_split.npz") as model:
                    assert np.array_equal(model["p"].ravel(), p)
                    assert np.array_equal(model["r"].ravel(), rho)
                assert np.array_equal(z[:, 0], variants["holdout"][-1][:, 1])
            samples.append(np.column_stack((p, z)))
        with np.load(SH / "metrics" / f"{sc}_valid.npz") as old:
            # Legacy trust.py used the same receiver IDs (97 for fit, 79 for calibration).
            target = variants["holdout"][-1][:, 1]
            tp, union = old["tp"], old["union"]
            assert np.all(tp <= target) and np.all(target <= union)
            use = target > 0
            shells.append((tp.sum(), union.sum(), (tp[use] / union[use]).sum(), use.sum()))
    total = {k: sum(int(a["triples"][k]) for a in scenes.values()) for k in counts}
    total["failure_rate"] = total["direct_fail"] / total["both_pass"]
    total["asymmetry_rate"] = total["reverse_fail"] / total["first_pass"]
    tp, union, total_iou, count = np.asarray(shells).sum(axis=0)
    res = dict(coding=check_coding(), triples=total, by_scene=scenes, hard_shells_micro=tp / union,
               hard_shells_macro=total_iou / count,
               receiver_IoU={name: agreement(v) for name, v in variants.items()})
    print(json.dumps(res, indent=2, default=lambda value: value.item(), allow_nan=False))


if __name__ == "__main__":
    main()
