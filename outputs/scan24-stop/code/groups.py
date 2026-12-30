"""Verify and aggregate using click weighting and equal scene weighting side by side."""

import csv
import sys
from pathlib import Path

import numpy as np


def main(out):
    groups = {
        "all_new": ["south", "dtu15", "dtu23", "kitchen", "train", "scan97"],
        "windows": ["south", "dtu15", "dtu23"],
        "other": ["kitchen", "train", "scan97"],
    }
    rows = list(csv.DictReader(open(out / "metrics/all_clicks.csv")))
    vals = []
    methods = sorted(set(r["method"] for r in rows if r["scene"] == "train"))
    for g, keys in groups.items():
        for m in methods:
            r = [v for v in rows if v["method"] == m and v["scene"] in keys]
            ious = np.array([float(v["iou"]) for v in r])
            wrong = np.array([int(v["other_px"]) for v in r])
            macro = np.mean(
                [np.mean([float(v["iou"]) for v in r if v["scene"] == k]) for k in keys]
            )
            vals.append(
                dict(
                    group=g,
                    method=m,
                    clicks=len(r),
                    scene_mIoU=macro,
                    click_mIoU=ious.mean(),
                    mean_recall=np.mean([float(v["recall"]) for v in r]),
                    leak_any=int((wrong > 0).sum()),
                    leak_1pct=sum(float(v["max_other"]) >= 0.01 for v in r),
                    leak_10pct=sum(float(v["max_other"]) >= 0.1 for v in r),
                    empty=sum(int(v["selected_px"]) == 0 for v in r),
                    clean50=int(((wrong == 0) & (ious >= 0.50)).sum()),
                    clean75=int(((wrong == 0) & (ious >= 0.75)).sum()),
                )
            )
    with (out / "metrics/aggregate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vals[0]))
        w.writeheader()
        w.writerows(vals)
    for d in vals:
        if d["group"] == "all_new" or (
            d["group"] == "windows"
            and d["method"] in ["ray_safe", "ray_check", "knn_safe", "fixed12_085"]
        ):
            print(
                *[round(v * 100, 2) if isinstance(v, float) else v for v in d.values()]
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
