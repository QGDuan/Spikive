"""Rebuild same-view numbers from stored masks and verify the photo inventory."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from check_clicks import compare
from sam_metrics import ARMS, blocks, groups, read


def check(root):
    base = root / "compare/sam"
    env = json.loads((base / "raw/machine.json").read_text())
    rec = []
    rows = iter(read(base / "by_click.csv"))
    scores = iter(read(base / "candidate_scores.csv"))
    manifest = json.loads(
        (base / "index.html")
        .read_text()
        .split('<script id="records" type="application/json">')[1]
        .split("</script>")[0]
    )
    files = {r["file"]: r for r in manifest["photos"]}
    assert len(files) == len(manifest["photos"]) == 545
    assert {str(p.relative_to(base)) for p in (base / "images").rglob("*.jpg")} == set(
        files
    )
    per_scene = {}
    for block in blocks(root):
        q = block["diag"]
        compare(next(scores), q)
        r = files.pop(q["file"])
        assert r["x"] == q["x"] and r["y"] == q["y"] and r["key"] == q["scene"]
        with Image.open(base / q["file"]) as im:
            assert im.size == (2048, 1530)
            im.load()
        ref = block["masks"]["sam"]
        gt = block["lab"] == q["window"]
        per_scene[q["scene"]] = per_scene.get(q["scene"], 0) + 1
        assert q["chosen"] == np.argmax([q[f"score_{k}"] for k in range(3)])
        assert r["pair"] == block["rows"]["ray_safe"]["iou_vs_sam"]
        for k, z in block["rows"].items():
            compare(next(rows), z)
            pred = block["masks"][k]
            a = np.count_nonzero(pred & gt)
            u = np.count_nonzero(pred | gt)
            assert abs(a / u - z["iou"]) < 1e-10
            assert z["other_px"] == np.count_nonzero(pred & (~gt) & (block["lab"] > 0))
            both = int(np.count_nonzero(pred & ref))
            union = int(np.count_nonzero(pred | ref))
            assert (both, union) == (z["sam_inter_px"], z["sam_union_px"])
            assert union > 0 and abs(both / union - z["iou_vs_sam"]) < 1e-10
            rec.append((z, block["ms"][k]))
    assert (
        not files
        and len(rec) == 545 * len(ARMS)
        and next(rows, None) is None
        and next(scores, None) is None
    )
    for r, v in zip(
        read(base / "by_scene.csv"), groups(rec, env["logical_cpus"]), strict=True
    ):
        compare(r, v)
        tab = manifest["stats"][v["scene"]][v["method"]]
        assert (
            tab["i"] == v["mean_iou"]
            and tab["a"] == v["mean_iou_vs_sam"]
            and tab["c"] == v["process_cpu_one_core_pct"]
            and tab["t"] == v["wall_ms_p50"]
        )
    with Image.open(base / "overview.png") as im:
        im.load()
    print(per_scene)
    print(
        "PASS",
        len(rec),
        "click-method pairs,",
        sum(len(v) for r, v in rec),
        "timed calls",
    )
    print(
        "PASS 545 full images, candidate selections, original points, manual and SAM IoU, leaks, CPU times and summaries"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    check(p.parse_args().root)
