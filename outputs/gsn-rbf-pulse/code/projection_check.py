"""Secondary visibility diagnostic, disjoint from primary score_rbf.py outputs.

For a fixed selection of 3D IDs, render selected, complement and all scene
colors in one stock CUDA call. Check against the renderer's own 1-T, plus an
independent CPU surfel replay (the cached pick maps' implementation). Never
use a different click, select new IDs in B, or mask GT by available coverage.
"""
from pathlib import Path
import tempfile
import gc
from statistics import fmean
import numpy as np
import torch

from score_rbf import (RUN, OUT, METRICS, PAIRS, Renderer, Suite, native, setup_device,
                       ground_truth, cases, score, read, save, fnv)
from dtu_scene import build, inputs, render
from rbf_engine import Packed

METHODS = ("pulse", "pulse_gate", "shape", "near")
SCENES = ("room", "lounge", "truck", "bonsai", "garden", "horse", "scan24", "scan97")
COUNT = np.count_nonzero


def click_key(row):
    return row["scene"], int(row["idx"]), int(row["view"]), row["method"]


def load_references():
    prior = {}
    for method in METHODS:
        for row in read(METRICS / f"scores_{method}.csv"):
            if row["direction"] == "A" and int(row["click"]) == 0:
                prior[click_key(row)] = row
    assert len(prior) == 113 * len(METHODS)
    preview = {}
    for row in read(RUN / "rbf/preview_oldpack.csv"):
        if row["method"] == "oldpack" and int(row["click"]) == 0:
            preview[click_key(row)[:3]] = row
    return prior, preview


def cpu_reference(path, raw, view, n, t, lib):
    """Replay all hits from the original independent CPU picker in a temp build."""
    p = path / "obs" / f"pick{t}.npz"
    if not p.exists():
        p = path / f"pick{t}.npz"
    pick, peak, hits = render(lib, raw, view, step=1, records=True)
    with np.load(p) as saved:
        assert np.array_equal(saved["ids"], pick), (path.name, t, "pick drift")
        if "best" in saved:
            assert np.allclose(saved["best"], peak, atol=1e-6), (path.name, t, "weight drift")
    assert -1 <= pick.min() and pick.max() < n
    xy = np.ascontiguousarray(hits["pix"])
    weight = np.ascontiguousarray(hits["w"])
    ix = np.ascontiguousarray(hits["id"])
    total = np.bincount(xy, weights=weight, minlength=pick.size).reshape(pick.shape)
    del hits
    def selected(active):
        keep = active[ix]
        return np.bincount(xy[keep], weights=weight[keep], minlength=pick.size).reshape(pick.shape)
    return pick, peak, total, selected


def paint(renderer, t, ids):
    # CUDA uses one shared transmittance for all three color channels.
    renderer.rgb.fill_(1.)
    renderer.rgb[:, 0].zero_()
    sel = torch.as_tensor(ids, device="cuda", dtype=torch.long)
    renderer.rgb[sel, 0] = 1.
    renderer.rgb[sel, 1] = 0.
    obj = renderer.render(renderer.camera(t), renderer.m, renderer.pipe,
                          renderer.bg, override_color=renderer.rgb)
    s, complement, white = obj["render"].cpu().numpy()
    alpha = obj["rend_alpha"][0].cpu().numpy()
    mass_err = max(float(np.max(np.abs(white-alpha))),
                   float(np.max(np.abs(s+complement-white))))
    assert np.isfinite(alpha).all() and np.isfinite(white).all()
    assert np.isfinite(s).all() and np.isfinite(complement).all() and mass_err < 1e-5
    assert s.min() >= 0 and (s-white).max() <= 1e-6
    return s, alpha, mass_err


def evaluate_camera(path, raw, renderer, t, tests, old, archive, preview, lib):
    view = renderer.v[t]
    n = len(renderer.rgb)
    picks, peak, total, selected = cpu_reference(path, raw, view, n, t, lib)
    rows, err, coverage = [], [], None
    for z, targets, decoded in tests:
        name, size, env, gt_by_view = targets
        if t not in gt_by_view:
            continue
        gt, neg = gt_by_view[t]
        for method in METHODS:
            ids = decoded[method][0]
            active = np.zeros(n, dtype=bool)
            active[ids] = True
            s, alpha, residual = paint(renderer, t, ids)
            err.append(residual)
            if coverage is None:
                coverage = alpha
            assert np.array_equal(alpha, coverage)
            assert gt.shape == picks.shape == s.shape
            tag = (path.name, z["idx"], t, method)
            ref = archive[tag]
            assert int(ref["seed"]) == z["seed"] and int(ref["hash"]) == fnv(ids)
            full = s >= .50
            norm = (alpha > .05) & (s >= .50 * alpha)
            top1 = (picks >= 0) & active[picks]
            cpu = selected(active)
            # Upper bound for raw recall. Selecting all 3D IDs gives all scene opacity.
            lost = gt & top1 & ~full
            useful = gt & ~full & norm
            row = dict(**z, name=name, size=size, env=env, view=t, source=t == z["src"],
                       method=method, n=len(ids), gt_px=COUNT(gt),
                       alpha_gt_mean=alpha[gt].mean(dtype="f8"),
                       alpha_gt_max=alpha[gt].max(), alpha_gt_median=np.median(alpha[gt]),
                       weight_gt_mean=s[gt].mean(dtype="f8"), peak_gt_mean=peak[gt].mean(dtype="f8"),
                       gt_scene_ge50=COUNT(gt & (alpha >= .50)), gt_scene_le05=COUNT(gt & (alpha <= .05)),
                       gt_no_pick=COUNT(gt & (picks < 0)),
                       full_lost_top1=COUNT(lost),
                       lost_le05=COUNT(lost & (alpha <= .05)),
                       lost_low=COUNT(lost & (alpha > .05) & (alpha < .50)),
                       lost_opaque=COUNT(lost & (alpha >= .50)),
                       lost_recovered_norm=COUNT(lost & norm),
                       recovered_norm=COUNT(useful), top1_missed_full=COUNT(gt & full & ~top1),
                       cpu_gpu_l1=np.abs(s-cpu).mean(), cpu_gpu_changed=COUNT((cpu >= .5) ^ full),
                       proxy_iou="", proxy_delta="")
            for label, candidate in (("full", full), ("norm", norm),
                                     ("top1", top1), ("cpu", cpu >= .50)):
                info = score(candidate, gt)
                for field, value in info.items():
                    row[f"{label}_{field}"] = value
                    if label == "full":
                        assert abs(float(ref[field]) - value) < 1e-12, (tag, field)
                row[f"{label}_bleed"] = "" if neg is None else COUNT(candidate & neg)
            if method == "pulse" and tag[:3] in preview:
                packed = old.click(z["seed"])[0]
                active.fill(False)
                active[packed] = True
                pilot = score((picks >= 0) & active[picks], gt)["iou"]
                row.update(proxy_iou=pilot, proxy_delta=pilot-row["top1_iou"])
                assert abs(pilot - float(preview[tag[:3]]["iou"])) < 1e-12
            rows.append(row)
    camera = dict(scene=path.name, view=t, width=view[1], height=view[2],
                  colmap_cx_offset=float(view[3][2] - view[1]/2),
                  colmap_cy_offset=float(view[3][3] - view[2]/2),
                  alpha_min=coverage.min(), alpha_max=coverage.max(), alpha_mean=coverage.mean(dtype="f8"),
                  alpha_gt05_rate=(coverage > .05).mean(), alpha_ge50_rate=(coverage >= .5).mean(),
                  pick_rate=(picks >= 0).mean(), max_mass_error=max(err),
                  cpu_gpu_alpha_l1=np.abs(total-coverage).mean(),
                  cpu_gpu_alpha_gt01_rate=(np.abs(total-coverage) > .01).mean(),
                  cpu_gpu_alpha_changed_rate=((total >= .5) ^ (coverage >= .5)).mean())
    return rows, camera


def run_scene(sc, lib, queries, fn, archive, preview):
    path = RUN / "scenes" / sc
    renderer = Renderer(path)
    gt = list(ground_truth(path, renderer))
    raw, _, _ = inputs(renderer.c)
    suite = Suite(path, METHODS, fn)
    old = Packed(OUT / f"models/{sc}_oldpack.bin")
    tests = [(z, gt[z["idx"]], suite.decode(z["seed"])) for z in queries if z["scene"] == sc]
    for t in PAIRS.get(sc, [23, 43, 1, 14] if sc == "scan97" else [23, 43]):
        out, camera = evaluate_camera(path, raw, renderer, t, tests, old, archive, preview, lib)
        print(sc, t, len(out), "checks done", "alpha mean", round(camera["alpha_mean"], 4),
              "CUDA white discrepancy", camera["max_mass_error"], flush=True)
        yield out, camera


def group_labels(row):
    if row["size"] == "dtu":
        yield row["scene"]
        if row["scene"] == "scan97" and row["view"] != 14:
            yield "scan97_clean"
        return
    d = "A" if row["source"] else "B"
    yield d
    yield f"{d}_{row['size']}"
    yield f"{d}_{row['scene']}"


def summary(rows):
    groups = {}
    for row in rows:
        for group in group_labels(row):
            groups.setdefault((group, row["method"]), []).append(row)
    for (group, method), data in groups.items():
        result = dict(group=group, method=method, n=len(data),
                      gt_px=sum(r["gt_px"] for r in data),
                      recall_ceiling=fmean(r["gt_scene_ge50"]/r["gt_px"] for r in data))
        for key in ("gt_scene_ge50", "gt_scene_le05", "gt_no_pick", "full_lost_top1",
                    "lost_le05", "lost_low", "lost_opaque", "lost_recovered_norm", "recovered_norm",
                    "top1_missed_full", "cpu_gpu_changed"):
            result[key] = sum(r[key] for r in data)
        for tag in ("full", "norm", "top1", "cpu"):
            result[f"{tag}_iou"] = fmean(r[f"{tag}_iou"] for r in data)
            result[f"{tag}_precision"] = fmean(r[f"{tag}_precision"] for r in data)
            result[f"{tag}_recall"] = fmean(r[f"{tag}_recall"] for r in data)
            result[f"{tag}_bleed"] = (sum(r[f"{tag}_bleed"] for r in data)
                                    if data[0][f"{tag}_bleed"] != "" else "")
            result[f"{tag}_fp"] = sum(r[f"{tag}_fp"] for r in data)
            result[f"{tag}_fn"] = sum(r[f"{tag}_fn"] for r in data)
        yield result


@torch.no_grad()
def main():
    driver = setup_device()
    queries = [z for z in cases(True) if z["click"] == 0]
    assert len(queries) == 60
    archive, preview = load_references()
    rows, cameras = [], []
    with tempfile.TemporaryDirectory() as td:
        lib = build(Path(td))
        fn = native()
        for sc in SCENES:
            for out, camera in run_scene(sc, lib, queries, fn, archive, preview):
                rows.extend(out)
                cameras.append(camera)
            gc.collect()
    sums = list(summary(rows))
    assert len(rows) == 113*4 and len(cameras) == 18
    assert sum(row["proxy_iou"] != "" for row in rows) == len(preview)
    save(METRICS / "projection.csv", rows)
    save(METRICS / "projection_views.csv", cameras)
    save(METRICS / "projection_summary.csv", sums)
    for row in sums:
        if row["group"] in ["A", "B", "scan24", "scan97", "A_room"]:
            print(row["group"], row["method"], *(round(row[f"{tag}_iou"], 5)
                                                for tag in ("full", "norm", "top1", "cpu")))


if __name__ == "__main__":
    main()
