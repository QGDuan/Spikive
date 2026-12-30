"""Diagnostic only. Compare 2D encoder and two frozen preprocessors on the
same full-image test clicks. Both 3D controls reproject on the same U15
geometry and set every invisible 3D entry to zero. No new estimates survive.
"""

from threshold15 import receipt, selftest, upper
import torch.nn.functional as F
from data15 import FIELDS, SCENES, SimpleNamespace, cameras, sha
from probes15 import M
from frozen15 import dst
from common15 import expand, queries, read, savecsv, truth
import gc
import json
from cuda_check import mkcam
import numpy as np
from render9_backend import overlay
from field15 import scene_field
import sys
import time
import torch
from prepare_alternatives15 import alt
from lift15 import pull


def outpath(sc, t, part):
    return M / f"extraction_bound/{sc}_{t}_{part}.csv"


def pixels(h, w):
    h1 = (torch.arange(h, device="cuda", dtype=torch.float32) + 0.5) * 2 / h - 1
    w1 = (torch.arange(w, device="cuda", dtype=torch.float32) + 0.5) * 2 / w - 1
    y, x = torch.meshgrid(h1, w1, indexing="ij")
    return torch.stack((x, y), -1).reshape(-1, 2)


def sample(f, uv):
    a = F.grid_sample(f[None], uv[None, None], padding_mode="border", align_corners=False)[0, :, 0]
    return F.normalize(a, dim=0)


def measure(out, t, label, rows, sim, ys):
    assert torch.isfinite(sim).all()
    res = []
    for k in range(0, len(rows), 3):
        labels = torch.stack([ys[r["idx"]].flatten() for r in rows[k : k + 3]])
        res.append(upper(sim[k : k + 3], labels))
    for q, arr in zip(rows, torch.cat(res).cpu().numpy(), strict=True):
        best, tp, p, g = arr
        assert abs(best - tp / (p + g - tp)) < 1e-12 and 0 <= best <= 1
        out.append(
            dict(
                **q,
                teacher=t,
                mode=label,
                gt=int(g),
                pixels=int(sim.shape[1]),
                tp=int(tp),
                size_pred=int(p),
                oracle_iou=best,
                precision=tp / p,
                recall=tp / g,
            )
        )


@torch.no_grad()
def gridtest(sc, t):
    start = time.monotonic()
    out = []
    seed = {}
    rows = [r for r in expand(queries(sc)) if r["split"] == "fresh"]
    v0 = rows[0]["src"]
    assert all(r["src"] == v0 for r in rows)
    views = [v0, *sorted({r["view"] for r in rows} - {v0})]
    control = {
        (int(r["q"]), int(r["view"])): float(r["oracle_iou"]) for r in read(receipt(sc, t, "field2d"))
    }
    for v in views:
        todo = [r for r in rows if r["view"] == v]
        ys = {i: torch.from_numpy(truth(sc, i, v)).cuda() for i in sorted({r["idx"] for r in todo})}
        h, w = next(iter(ys.values())).shape
        uv = pixels(h, w)
        with np.load(dst / f"held/{t}/{sc}/{v}.npz") as z:
            assert [h, w] == z["hw"].tolist()
            raw = z["encoder" if t.startswith("sam") else "native"]
            altgrid = alt(t, sc, z["encoder" if t == "sam1" else "native"])
            fields = (("encoder", raw), ("base_2d", z["grid"]), ("other_2d", altgrid))
        for label, data in fields:
            f = torch.from_numpy(data.astype("f4")).cuda()
            if v == v0:
                idx = [r["y"] * w + r["x"] for r in todo]
                q = sample(f, uv[idx]).T.contiguous()
                seed[label] = {r["q"]: z for r, z in zip(todo, q, strict=True)}
            q = torch.stack([seed[label][r["q"]] for r in todo])
            # Keep raw 1280-D grids below the shared memory budget.
            sim = torch.empty((len(todo), h * w), device="cuda")
            size = 8192 if len(f) > 256 else 32768
            for k in range(0, h * w, size):
                sim[:, k : k + size] = q @ sample(f, uv[k : k + size])
            measure(out, t, label, todo, sim, ys)
            del sim, q, f
        del uv, ys
    checks = [abs(a["oracle_iou"] - control[a["q"], a["view"]]) for a in out if a["mode"] == "base_2d"]
    assert len(checks) == len(rows) and len(out) == 3 * len(rows)
    assert max(checks) < 0.001, (sc, t, max(checks))
    savecsv(outpath(sc, t, "grid"), out)
    print(
        sc,
        t,
        "grid",
        len(out),
        max(checks),
        round(time.monotonic() - start, 2),
        round(torch.cuda.max_memory_reserved() / 2**20),
        flush=True,
    )


@torch.no_grad()
def pairtest(fn, sc, t):
    start = time.monotonic()
    rows = [r for r in expand(queries(sc)) if r["split"] == "fresh"]
    v0 = rows[0]["src"]
    views = [v0, *sorted({r["view"] for r in rows} - {v0})]
    root, inputs, _, held, train, _ = cameras(sc)
    assert set(views) <= set(held) and set(views).isdisjoint(train)
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
    info, model = scene_field(sc, t, "U15")
    proof = read(M / f"alternative_proof/{sc}_{t}.csv")
    from rays15 import observations

    args = observations(sc, t)
    assert list(args["views"]) == train
    out = []
    for label, folder in [("base_alpha", "grids32"), ("other_alpha", "alternatives")]:
        ref = {
            int(r["view"]): r for r in proof if (r["setting"] == "original") == (label == "base_alpha")
        }
        f, hashes = pull(dst / f"{folder}/{t}/{sc}", **args)
        assert sha(f) == ref[v0]["field"]
        assert sha(json.dumps(hashes, sort_keys=True).encode()) == ref[v0]["ray_grids"]
        model._semantic = torch.from_numpy(f).cuda()
        for view in views:
            todo = [r for r in rows if r["view"] == view]
            ys = {
                i: torch.from_numpy(truth(sc, i, view)).cuda() for i in sorted({r["idx"] for r in todo})
            }
            h, w = next(iter(ys.values())).shape
            cam = mkcam(root, inputs[view])
            cam._semantic_cpu = cam._semantic_cuda_cache = torch.zeros((32, h, w), device="cuda")
            proj = fn(cam, model, pipe, bg)
            assert sha(proj["rend_alpha"][0].cpu().numpy()) == ref[view]["alpha"]
            values = F.normalize(proj["frozen_render"].flatten(1), dim=0)
            del cam, proj
            if view == v0:
                idx = [r["y"] * w + r["x"] for r in todo]
                x = values[:, idx].T.contiguous()
                seed = {r["q"]: z for r, z in zip(todo, x, strict=True)}
            q = torch.stack([seed[r["q"]] for r in todo])
            measure(out, t, label, todo, q @ values, ys)
            del values, q, ys
    assert len(out) == 2 * len(rows)
    savecsv(outpath(sc, t, "pair"), out)
    print(
        sc,
        t,
        "pair",
        len(out),
        round(time.monotonic() - start, 2),
        round(torch.cuda.max_memory_reserved() / 2**20),
        flush=True,
    )


def execute():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        1.32 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selftest()
    fn = overlay()
    for sc in SCENES:
        for t in FIELDS:
            if outpath(sc, t, "grid").exists():
                continue
            gridtest(sc, t)
            gc.collect()
            torch.cuda.empty_cache()
    todo = [(sc, t) for sc in SCENES for t in FIELDS]
    while todo:
        pending = []
        for sc, t in todo:
            if outpath(sc, t, "pair").exists():
                continue
            if not (M / f"alternatives/{sc}_{t}.csv").exists():
                pending.append((sc, t))
                continue
            pairtest(fn, sc, t)
            gc.collect()
            torch.cuda.empty_cache()
        todo = pending
        if "--current" in sys.argv:
            break
        if todo:
            time.sleep(5)
    print("remaining", len(todo), flush=True)


if __name__ == "__main__":
    execute()
