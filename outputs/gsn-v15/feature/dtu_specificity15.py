"""Identity stress test. Distinguishing one window from other windows is
different from distinguishing it from mostly wall and background pixels.
Held-out masks are used only in this post hoc diagnostic, never in training.
"""

from field15 import peak, scene_field
from data15 import FIELDS, SimpleNamespace, Z, cameras, sha
from probes15 import M, auc, features2d, norm, select
import gc
from cuda_check import mkcam
import numpy as np
from render9_backend import overlay
from grid7 import plan
from common15 import expand, queries, read, savecsv
import torch
from collections import defaultdict


def source(sc, view):
    def gt(i):
        with np.load(Z.parent.parent / f"work/interactive/rbf/evaluation/{sc}_{i}_{view}.npz") as z:
            return z["gt"].astype(bool), z["neg"].astype(bool)

    if sc == "scan24":
        pairs = [gt(i) for i in range(16)]
        pos = [a for a, b in pairs]
        total = np.sum(np.stack(pos), axis=0)
        assert total.max() == 1 and all(np.array_equal((total > 0) & ~a, b) for a, b in pairs)
        pix = [np.flatnonzero(a) for a in pos]
        hw = pos[0].shape
    else:
        a, b = gt(0)
        hw = a.shape
        assert not np.any(a & b)
        rng = np.random.default_rng(35175 + view)
        pix = [select(a, rng, n=4096), select(b, rng, n=4096)]
    prompts = {r["q"]: r["y"] * hw[1] + r["x"] for r in queries(sc) if r["src"] == view}
    idx = np.unique(np.concatenate([*pix, np.asarray(list(prompts.values()), dtype="i8")]))
    y, x = np.divmod(idx, hw[1])
    return dict(
        idx=idx,
        xy=np.c_[x, y].astype("f4"),
        hw=hw,
        regions=[np.searchsorted(idx, i) for i in pix],
        prompts={k: int(np.searchsorted(idx, i)) for k, i in prompts.items()},
    )


def gather(fn, sc, t, version, maps):
    info, m = scene_field(sc, t, version)
    root, inputs, _, held, train, _ = cameras(sc)
    bg = torch.zeros(3, device="cuda")
    cfg = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
    records = {int(r["view"]): r for r in read(M / f"fieldproof/{sc}_{t}_{version}.csv")}
    peakonly = {}
    alpha = {}
    for v, o in maps.items():
        assert v in held and v not in train
        cam = mkcam(root, inputs[v])
        cam._semantic_cpu = cam._semantic_cuda_cache = torch.zeros((32, *o["hw"]), device="cuda")
        proj = fn(cam, m, cfg, bg)
        assert sha(proj["rend_alpha"][0].cpu().numpy()) == records[v]["alpha"]
        alpha[v] = norm(proj["frozen_render"].view(32, -1)[:, o["idx"]].T.cpu())
        with np.load(peak(sc, t, v, version)) as z:
            p = z["ids"]
        assert sha(p) == records[v]["ids"]
        ids = p.flat[o["idx"]]
        vals = m._semantic[np.maximum(ids, 0)].cpu()
        vals[ids < 0] = 0
        peakonly[v] = norm(vals)
        del proj, cam
    return {version + "_peak": peakonly, version + "_alpha": alpha}


def compare(sc, t, maps, collection):
    out = []
    q = list(expand(queries(sc)))
    for label, grids in collection.items():
        for v, o in maps.items():
            jobs = [r for r in q if r["view"] == v]
            prompts = torch.stack([grids[r["src"]][maps[r["src"]]["prompts"][r["q"]]] for r in jobs])
            sim = (prompts @ grids[v].T).numpy()
            classes = o["regions"]
            for j, r in enumerate(jobs):
                i = r["idx"]
                s = sim[j]
                scores = np.array([s[z].mean() for z in classes])
                pick = np.argmax(scores)
                neg = np.concatenate([s[ix] for k, ix in enumerate(classes) if i != k])
                margin = scores[i] - np.delete(scores, i).max()
                out.append(
                    dict(
                        **r,
                        teacher=t,
                        mode=label,
                        positive=len(classes[i]),
                        distractor=len(neg),
                        rank_auc=auc(s[classes[i]], neg),
                        region_rank=1 + int((scores > scores[i]).sum()),
                        unique_winner=int(margin > 0),
                        winner=int(pick),
                        margin=float(margin),
                    )
                )
    return out


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        1.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    fn = overlay()
    allrows = []
    for sc in ["scan24", "scan97"]:
        maps = {v: source(sc, v) for v in plan[sc]["test"]}
        for t in FIELDS:
            c = features2d(t, sc, maps)
            for v in ("U14", "X15", "D15", "U15", "R15"):
                c.update(gather(fn, sc, t, v, maps))
            rows = compare(sc, t, maps, c)
            allrows += rows
            print(sc, t, len(rows), flush=True)
            del c
            gc.collect()
            torch.cuda.empty_cache()
    savecsv(M / "dtu_pairs.csv", allrows)
    g = defaultdict(list)
    for row in allrows:
        g[row["scene"], row["teacher"], row["mode"], row["split"], row["source"]].append(row)
    result = []
    for (sc, t, label, s, where), rr in sorted(g.items()):
        result.append(
            dict(
                scene=sc,
                teacher=t,
                mode=label,
                split=s,
                source=where,
                n=len(rr),
                **{
                    k: np.mean([r[k] for r in rr])
                    for k in ["rank_auc", "region_rank", "unique_winner", "margin"]
                },
            )
        )
    savecsv(M / "dtu_summary.csv", result)


if __name__ == "__main__":
    main()
