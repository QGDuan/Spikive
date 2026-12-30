"""Post-hoc, GT-assisted ceiling for one cosine threshold on each entire
image. No threshold, mask, neuron label or training data is produced.
Even ties spanning different objects are taken together. No connectivity.
"""

from field15 import peak, scene_field, stamp
from data15 import FIELDS, SCENES, SimpleNamespace, cameras, sha
from probes15 import M
from frozen15 import dst
import gc
from cuda_check import mkcam
import numpy as np
from render9_backend import overlay
from common15 import expand, queries, read, savecsv, truth
import sys
import time
import torch
import torch.nn.functional as F


def receipt(sc, t, v):
    return M / f"threshold/{sc}_{t}_{v}.csv"


def upper(sim, gt):
    """Exact for the supplied FP32 scores. Empty label is disallowed."""
    assert sim.ndim == 2 and sim.shape == gt.shape
    vals, order = torch.sort(sim, dim=-1, descending=True)
    active = torch.ones_like(gt)
    active[:, :-1] = vals[:, :-1] != vals[:, 1:]
    ranks = torch.arange(1, len(vals[0]) + 1, device=sim.device, dtype=torch.int32)
    tp = gt.gather(1, order).cumsum(-1, dtype=torch.int32)
    count = tp[:, -1:]
    iou = tp.double() / (count + ranks - tp)
    # Equal-score ties cannot be independently labelled.
    iou.masked_fill_(~active, -1)
    win = iou.max(-1, keepdim=True)
    return torch.cat([win.values, tp.gather(1, win.indices), win.indices + 1, count], 1)


def selftest():
    x = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [0.9, 0.01, 0.01, 0.1, 0.7, 0.7],
            [0, 0, 0, 0, 0, 0],
            [0, 0.1, 1, 1, 0.3, 0.5],
        ]
    )
    y = torch.tensor(
        [[1, 0, 0, 0, 0, 0], [1, 0, 1, 0, 1, 0], [1, 1, 0, 1, 0, 1], [0, 0, 1, 1, 0, 0]]
    ).bool()
    reference = [
        max((a & (p >= z)).sum().double() / (a | (p >= z)).sum() for z in p) for p, a in zip(x, y)
    ]
    assert torch.equal(upper(x, y)[:, 0], torch.tensor(reference))
    assert torch.equal(upper(x.cuda(), y.cuda())[:, 0].cpu(), torch.tensor(reference))


def create_grid(data, h, w):
    v = torch.from_numpy(data).cuda()
    g = (torch.arange(h, device=v.device, dtype=torch.float32) + 0.5) * 2 / h - 1
    a = (torch.arange(w, device=v.device, dtype=torch.float32) + 0.5) * 2 / w - 1
    y, x = torch.meshgrid(g, a, indexing="ij")
    pixel = torch.stack((x, y), -1)
    values = F.grid_sample(v[None], pixel[None], padding_mode="border", align_corners=False)[0]
    return F.normalize(values.flatten(1), dim=0)


def scenescores(sc, t, label, view, params):
    root, inputs, fn, model, bg, pipe, proof = params
    if label == "field2d":
        with np.load(dst / f"held/{t}/{sc}/{view}.npz") as z:
            h, w = map(int, z["hw"])
            yield label, create_grid(z["grid"], h, w)
        return
    cam = mkcam(root, inputs[view])
    h, w = cam.image_height, cam.image_width
    cam._semantic_cpu = cam._semantic_cuda_cache = torch.zeros((32, h, w), device="cuda")
    out = fn(cam, model, pipe, bg)
    assert sha(out["rend_alpha"][0].cpu().numpy()) == proof[view]["alpha"]
    composite = F.normalize(out["frozen_render"].flatten(1), dim=0)
    del cam, out
    yield label + "_alpha", composite
    del composite
    with np.load(peak(sc, t, view, label)) as z:
        ids = z["ids"]
    assert sha(ids) == proof[view]["ids"] and ids.shape == (h, w)
    ix = torch.from_numpy(ids.reshape(-1).astype("i8")).cuda()
    f = model._semantic.index_select(0, ix.clamp_min(0))
    f[ix < 0] = 0
    yield label + "_peak", F.normalize(f.T, dim=0)


@torch.no_grad()
def evaluate(fn, sc, t, label):
    start = time.monotonic()
    rows = [r for r in expand(queries(sc)) if r["split"] == "fresh"]
    sources = {r["src"] for r in rows}
    assert len(sources) == 1 and all(r["direction"] == "A" for r in rows)
    v0 = next(iter(sources))
    views = [v0, *sorted({r["view"] for r in rows} - sources)]
    root, inputs, _, held, train, _ = cameras(sc)
    assert set(views) <= set(held) and set(views).isdisjoint(train)
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
    model = proof = None
    if label != "field2d":
        info, model = scene_field(sc, t, label)
        proof = {int(r["view"]): r for r in read(M / f"fieldproof/{sc}_{t}_{label}.csv")}
        assert all(r["feature"] == info["feature_sha"] for r in proof.values())
    params = (root, inputs, fn, model, bg, pipe, proof)
    seeds = {}
    final = []
    for v in views:
        todo = [r for r in rows if r["view"] == v]
        ys = {i: torch.from_numpy(truth(sc, i, v)).cuda() for i in sorted({r["idx"] for r in todo})}
        h, w = next(iter(ys.values())).shape
        for mode, f in scenescores(sc, t, label, v, params):
            assert f.shape == (32, h * w) and torch.isfinite(f).all()
            if v == v0:
                col = [r["y"] * w + r["x"] for r in todo]
                qs = f[:, col].T.contiguous()
                seeds[mode] = {r["q"]: q for q, r in zip(qs, todo, strict=True)}
            results = []
            for k in range(0, len(todo), 3):
                part = todo[k : k + 3]
                q = torch.stack([seeds[mode][r["q"]] for r in part])
                labels = torch.stack([ys[r["idx"]].flatten() for r in part])
                results.append(upper(q @ f, labels))
            for r, a in zip(todo, torch.cat(results).cpu().numpy(), strict=True):
                best, tp, p, g = a
                assert abs(best - tp / (p + g - tp)) < 1e-12 and 0 <= best <= 1
                final.append(
                    dict(
                        **r,
                        teacher=t,
                        mode=mode,
                        gt=int(g),
                        pixels=int(h * w),
                        tp=int(tp),
                        size_pred=int(p),
                        oracle_iou=best,
                        precision=tp / p,
                        recall=tp / g,
                    )
                )
            del f
    assert len(final) == len(rows) * (1 if label == "field2d" else 2)
    savecsv(receipt(sc, t, label), final)
    print(
        sc,
        t,
        label,
        len(final),
        round(time.monotonic() - start, 2),
        round(torch.cuda.max_memory_reserved() / 2**20),
        flush=True,
    )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        1.33 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selftest()
    fn = overlay()
    arms = (
        ("X15", "D15", "R15")
        if "--controls" in sys.argv
        else ("field2d", "U14", "U15", "X15", "D15", "R15")
    )
    todo = [(sc, t, v) for sc in SCENES for t in FIELDS for v in arms]
    while todo:
        pending = []
        for job in todo:
            if receipt(*job).exists():
                continue
            if job[2] != "field2d" and not stamp(*job).exists():
                pending.append(job)
                continue
            evaluate(fn, *job)
            gc.collect()
            torch.cuda.empty_cache()
        todo = pending
        if "--current" in sys.argv:
            break
        if todo:
            time.sleep(5)
    print("remaining", len(todo), flush=True)


if __name__ == "__main__":
    run()
