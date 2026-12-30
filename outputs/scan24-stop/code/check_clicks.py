"""Offline consistency check across click metadata, masks, repetitions, CPU time and image inventory."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from click_summary import (
    METHODS,
    blocking_records,
    clocks,
    entries,
    frame_data,
    summarize,
)


def read(file):
    with file.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def compare(row, expect):
    assert row.keys() == expect.keys()
    for k, v in expect.items():
        if isinstance(v, (float, np.floating)):
            assert np.isclose(v, float(row[k]), rtol=1e-10, atol=1e-11), (k, v, row[k])
        else:
            assert str(v) == row[k], (k, v, row[k])


def verify(root):
    path = root / "compare"
    env = [
        json.loads((path / name / "machine.json").read_text())
        for name in ("raw", "blocking")
    ]
    assert env[0]["methods"] == list(METHODS)
    assert set(env[1]["methods"]) == {"knn_safe", "ray_safe", "fixed12_085"}
    assert env[0]["logical_cpus"] == env[1]["logical_cpus"]
    assert env[0]["gpu"] == env[1]["gpu"]
    base = read(root / "metrics/all_clicks.csv")
    manifest = json.loads(
        (path / "index.html")
        .read_text()
        .split('<script id="records" type="application/json">')[1]
        .split("</script>")[0]
    )
    files = {p["file"] for p in manifest["photos"]}
    assert len(files) == len(manifest["photos"]) == 545
    assert {str(f.relative_to(path)) for f in (path / "images").rglob("*.jpg")} == files
    records = [[], []]
    for (scene, src), item in entries(root).items():
        tab = blocking_records(path, scene, src, env[1])
        count = 0
        for block, images, ps, lbl in frame_data(scene, src, item, path, base, env[0]):
            r = block["ray_safe"]["row"]
            files.remove(r["file"])
            with Image.open(path / r["file"]) as img:
                assert img.size == (2048, 1528)
                img.load()
            for v in block.values():
                records[0].append((v["row"], v["measure"]))
            for k in env[1]["methods"]:
                ms = tab.pop((r["click"], k))
                records[1].append(
                    (dict(block[k]["row"], **clocks(ms, env[1]["logical_cpus"])), ms)
                )
            count += 1
        assert not tab
        print("PASS", scene, src, count)
    assert not files
    with Image.open(path / "overview.png") as a:
        a.load()
    for rec, m, tag in zip(records, env, ["", "blocking_"]):
        assert len(rec) == 545 * len(m["methods"])
        assert all(0 < dec < wall and cpu > 0 for r, ts in rec for wall, cpu, dec in ts)
        rows = read(path / (tag + "by_click.csv"))
        for v, (r, _) in zip(rows, rec, strict=True):
            compare(v, r)
        group = read(path / (tag + "by_scene.csv"))
        for v, r in zip(group, summarize(rec, m), strict=True):
            compare(v, r)
            data = manifest["stats"][v["scene"]][v["method"]]
            assert abs(float(v["mean_iou"]) - data["i"]) < 1e-10
            assert (
                abs(float(v["process_cpu_one_core_pct"]) - data["bc" if tag else "c"])
                < 1e-9
            )
            assert abs(float(v["wall_ms_p50"]) - data["bt" if tag else "t"]) < 1e-9
        print(
            "PASS",
            tag or "default",
            len(rec),
            "queries,",
            sum(len(v) for r, v in rec),
            "timed calls",
        )
    print(
        "PASS all 545 comparison sheets, source and verification masks, links, CPU and latency tables"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    verify(p.parse_args().root)
