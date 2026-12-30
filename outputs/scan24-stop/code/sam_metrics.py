"""Recompute reference and pairwise IoU in the clicked view. SAM gets one identical positive point."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from click_summary import METHODS, POS, SCENES, entries, image, target

HERE = Path(__file__).resolve().parent
ARMS = {"sam": ("SAM · ViT-H", "单正点 · 最高预测质量"), **METHODS}


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def times(values, n):
    wall, cpu = np.asarray(values, dtype=np.float64).T
    assert (wall > 0).all() and (cpu > 0).all()
    pct = cpu.sum() / wall.sum() * 100
    return dict(
        runs=len(wall),
        wall_ms_p50=float(np.median(wall) / 1e6),
        wall_ms_p95=float(np.percentile(wall, 95) / 1e6),
        process_cpu_one_core_pct=float(pct),
        process_cpu_machine_pct=float(pct / n),
        cpu_ms_mean=float(cpu.mean() / 1e6),
    )


def rates(mask, lab, area, num, ref):
    tp = np.bincount(lab[mask], minlength=len(area))
    total = int(tp.sum())
    hit = int(tp[num])
    u = total + int(area[num]) - hit
    assert u > 0
    tp[[0, num]] = 0
    inter = int((mask & ref).sum())
    union = int((mask | ref).sum())
    return dict(
        iou=hit / u,
        precision=hit / max(1, total),
        recall=hit / int(area[num]),
        hit_px=hit,
        selected_px=total,
        target_px=int(area[num]),
        other_px=int(tp.sum()),
        max_other=float((tp[1:] / area[1:]).max()),
        sam_inter_px=inter,
        sam_union_px=union,
        iou_vs_sam=inter / union if union else None,
    )


def by_frame(root, scene, src, item, env):
    folder = root / "compare"
    prefix = f"{scene}_{src}"
    raw = folder / "sam/raw"
    maps = (
        json.loads((HERE / "panes.json").read_text())["test"]
        if scene == "scan24"
        else json.loads((HERE / "labels" / f"{scene}.json").read_text())
    )
    im = image(item["a"])
    lab = np.zeros(im.shape[:2], "u1")
    polygons = [np.array(z, "i4").reshape(-1, 2) for z in maps[str(src)]]
    for num, p in enumerate(polygons, 1):
        x = np.zeros_like(lab)
        cv2.fillPoly(x, [p], 1)
        assert not np.any((x > 0) & (lab > 0))
        lab[x > 0] = num
    area = np.bincount(lab.ravel())
    with np.load(raw / f"{prefix}_pred.npz") as z:
        ids = z["indices"]
        scores = z["scores"]
        assert np.array_equal(ids, scores.argmax(1))
        assert np.array_equal(z["points"], item["points"])
        candidates = z["candidates"]
        enc = float(np.median(z["encode_ns"][:, 0]) / 1e6)
    with np.load(folder / "raw" / f"{prefix}_masks.npz") as z:
        gs = {k: z["src_" + k] for k in METHODS}
    samples = defaultdict(list)
    for r in read(raw / f"{prefix}_raw.csv"):
        key = int(r["click"]), r["method"]
        assert int(r["repeat"]) == len(samples[key])
        samples[key].append((int(r["wall_ns"]), int(r["process_cpu_ns"])))
    assert len(samples) == len(ids) * len(ARMS) and all(
        len(m) == env["repeat"] for m in samples.values()
    )
    for j, (x, y, seed) in enumerate(item["points"]):
        num, loc = 1 + j // 5, j % 5
        assert lab[y, x] == num
        choices = np.unpackbits(candidates[j], axis=-1, count=lab.shape[1]).view(bool)
        ref = choices[ids[j]]
        masks = {
            "sam": ref,
            **{
                k: np.unpackbits(z[j], axis=1, count=lab.shape[1]).view(bool)
                for k, z in gs.items()
            },
        }
        q = [rates(mask, lab, area, num, ref)["iou"] for mask in choices]
        info = dict(
            scene=scene,
            src=src,
            window=num,
            target=target(scene, num),
            point=loc,
            position=POS[loc],
            click=j,
            x=x,
            y=y,
            seed=seed,
            file=f"images/{scene}/v{src:04d}_t{num:02d}_p{loc}_x{x}_y{y}.jpg",
        )
        diag = dict(
            **info,
            chosen=int(ids[j]),
            sam_encoder_ms=enc,
            best_of_three_iou=max(q),
            **{f"score_{i}": float(v) for i, v in enumerate(scores[j])},
            **{f"iou_{i}": v for i, v in enumerate(q)},
        )
        rows = {}
        for k, mask in masks.items():
            ms = samples[j, k]
            row = dict(
                **info,
                method=k,
                **rates(mask, lab, area, num, ref),
                **times(ms, env["logical_cpus"]),
            )
            row["manual_delta_vs_sam"] = row["iou"] - q[ids[j]]
            rows[k] = row
        yield dict(
            rows=rows,
            ms={k: samples[j, k] for k in masks},
            diag=diag,
            im=im,
            lab=lab,
            poly=polygons[num - 1],
            masks=masks,
            steps=item["iters"],
        )


def blocks(root, partial=False):
    raw = root / "compare/sam/raw"
    env = json.loads((raw / "machine.json").read_text())
    for (key, src), item in entries(root).items():
        if partial and not (raw / f"{key}_{src}_raw.csv").exists():
            continue
        yield from by_frame(root, key, src, item, env)


def groups(records, n):
    result = []
    for key in [*SCENES, "new_windows", "all_windows", "new_six", "main_seven"]:
        req = {
            "new_windows": ["south", "dtu15", "dtu23"],
            "all_windows": ["scan24", "south", "dtu15", "dtu23"],
            "new_six": [s for s in SCENES if s not in ["scan24", "control24"]],
            "main_seven": [s for s in SCENES if s != "control24"],
        }.get(key, [key])
        for k in ARMS:
            items = [
                (r, m) for r, m in records if r["scene"] in req and r["method"] == k
            ]
            if not items:
                continue
            rs = [r for r, m in items]
            measures = [m for r, v in items for m in v]
            pair = [r["iou_vs_sam"] for r in rs if r["iou_vs_sam"] is not None]
            result.append(
                dict(
                    scene=key,
                    method=k,
                    clicks=len(rs),
                    mean_iou=float(np.mean([r["iou"] for r in rs])),
                    mean_iou_vs_sam=float(np.mean(pair)) if pair else None,
                    pair_count=len(pair),
                    wins_over_sam=sum(r["manual_delta_vs_sam"] > 0 for r in rs),
                    ties_with_sam=sum(r["manual_delta_vs_sam"] == 0 for r in rs),
                    leak_any=sum(r["other_px"] > 0 for r in rs),
                    leak_1pct=sum(r["max_other"] >= 0.01 for r in rs),
                    empty=sum(r["selected_px"] == 0 for r in rs),
                    clean50=sum(r["other_px"] == 0 and r["iou"] >= 0.5 for r in rs),
                    **times(measures, n),
                )
            )
    return result
