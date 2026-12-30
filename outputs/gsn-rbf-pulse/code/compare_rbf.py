"""Paired analyses of score_rbf.py output. Requires Python 3.9+ only.

Use "python compare_rbf.py method1 method2" after scoring those model files.
Rows are equally weighted within each explicit slice. Include neither the DTU
views in the 43-object primary score nor the reverse trials in forward scores.
Win/tie/loss pertains to scored rows, not statistically independent objects.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Iterable

METRICS = Path(__file__).resolve().parents[1] / "metrics"
BASELINES = ("knn", "near", "pulse", "L2", "check", "global", "near_gate", "pulse_gate")
PAIR_KEYS = ("scene", "idx", "direction", "click", "src", "view")
ROW_KEYS = PAIR_KEYS + ("name", "size", "env", "source", "local_view", "x", "y", "seed", "gt_px")
COUNTS = {"all": 43, "small": 26, "large": 17, "five": 215, "B": 34,
          "B_five": 170, "reverse": 34, "reverse_five": 170, "reverse_cross": 34,
          "reverse_cross_five": 170, "scan24": 32, "scan97": 4,
          "scan97_clean": 3, "scan97_cross": 2}


def load(tag):
    with (METRICS / f"scores_{tag}.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keys = [tuple(z[k] for k in PAIR_KEYS) for z in rows]
    assert len(keys) == len(set(keys)) in (421, 761), (tag, len(keys))
    assert all(z["method"] == tag for z in rows)
    for z in rows:
        tp = int(z["px"]) - int(z["fp"])
        assert tp + int(z["fn"]) == int(z["gt_px"])
        assert abs(float(z["iou"]) - tp / (int(z["gt_px"]) + int(z["fp"]))) < 1e-12
    return dict(zip(keys, rows))


def save(name, rows):
    dest = METRICS / name
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def physical(z):
    # lounge and room are different trajectory intervals from the same environment.
    return "room" if z["scene"] == "lounge" else z["scene"]


def groups(z) -> Iterable[str]:
    scene = z["scene"]
    source = z["source"] == "True"
    center = int(z["click"]) == 0
    if z["size"] == "dtu":
        yield scene
        yield f"{scene}_v{z['view']}"
        if z["local_view"] == "False":
            if scene == "scan97":
                yield "scan97_clean"
            if not source:
                yield scene + "_cross"
        return
    if z["direction"] == "B":
        tag = "reverse" if source else "reverse_cross"
        yield tag + "_five"
        if center:
            yield tag
        return
    if source:
        yield "five"
        yield "five_" + z["size"]
        if center:
            yield "all"
            yield z["size"]
            yield z["env"]
            yield scene
            yield scene + "_" + z["size"]
            yield z["env"] + "_" + z["size"]
    else:
        yield "B_five"
        if center:
            yield "B"
            yield "B_" + z["size"]
            yield "B_" + scene


def describe(group, tag, rows):
    def avg(field):
        # Reading out a dense mask has no pulse waves or edge count.
        return fmean(float(z[field]) for z in rows) if all(z[field] != "" for z in rows) else ""
    bleed = [int(z["bleed"]) for z in rows if z["bleed"] != ""]
    return dict(group=group, method=tag, n=len(rows), iou=avg("iou"),
                precision=avg("precision"), recall=avg("recall"),
                bleed=sum(bleed) if bleed else "", waves=avg("waves"),
                reads=avg("reads"), selected=avg("n"),
                physical_scenes=len({physical(z) for z in rows}),
                targets=len({(z["scene"], z["idx"]) for z in rows}),
                zeros=sum(float(z["iou"]) == 0 for z in rows),
                fp_px=sum(int(z["fp"]) for z in rows), fn_px=sum(int(z["fn"]) for z in rows),
                leak_views=sum(x > 0 for x in bleed) if bleed else "")


def paired(group, tag, ref, a, b):
    differences = [float(x["iou"]) - float(y["iou"]) for x, y in zip(a, b)]
    delta = fmean(differences)
    # Descriptive sensitivity to omitting one physical scene, no IID claim.
    scenes = sorted({physical(z) for z in a})
    omit = [fmean(d for z, d in zip(a, differences) if physical(z) != sc) for sc in scenes] if len(scenes) > 1 else []
    wins = sum(d > 1e-12 for d in differences)
    losses = sum(d < -1e-12 for d in differences)
    return dict(group=group, method=tag, reference=ref, n=len(a), delta=delta,
                wins=wins, ties=len(a) - wins - losses, losses=losses,
                omit_scene_min=min(omit) if omit else "", omit_scene_max=max(omit) if omit else "",
                min_delta=min(differences), max_delta=max(differences),
                changed_ids=sum(x["hash"] != y["hash"] for x, y in zip(a, b)),
                abs_delta=fmean(map(abs, differences)))


def run(methods, suffix=""):
    tags = list(dict.fromkeys([*BASELINES, *methods]))
    archive = {m: load(m) for m in tags}
    primary = archive["pulse"]
    reverse = all(len(v) == 761 for v in archive.values())
    if not reverse:
        print("At least one model was scored forward only. Excluding B-clicks for every method.")
    aligned = defaultdict(list)
    flat = []
    for key, z in primary.items():
        if not reverse and z["direction"] == "B":
            continue
        meta = {k: z[k] for k in ROW_KEYS}
        for tag, data in archive.items():
            assert all(data[key][k] == v for k, v in meta.items()), (tag, key, "mismatched metadata")
        for g in groups(z):
            aligned[g].append(key)
        flat.append({**meta, **{tag: data[key]["iou"] for tag, data in archive.items()}})
    for group, expected in COUNTS.items():
        if reverse or not group.startswith("reverse"):
            assert len(aligned[group]) == expected, (group, len(aligned[group]))
    assert len(flat) == (761 if reverse else 421)
    order = [k for k in COUNTS if k in aligned] + sorted(set(aligned).difference(COUNTS))
    summary, deltas = [], []
    print("group n", *tags)
    for group in order:
        keys = aligned[group]
        selection = {m: [data[k] for k in keys] for m, data in archive.items()}
        table = [describe(group, tag, rows) for tag, rows in selection.items()]
        summary.extend(table)
        if group in COUNTS or group in {"truck", "garden", "room", "bonsai", "lounge", "horse"}:
            print(group, len(keys), *(f"{row['iou']:.5f}" for row in table))
        for tag, a in selection.items():
            for ref, b in selection.items():
                if tag != ref and (ref in ("pulse", "pulse_gate", "near", "L2", "check") or tag in methods):
                    deltas.append(paired(group, tag, ref, a, b))
    save(f"comparison{suffix}.csv", summary)
    save(f"comparison_paired{suffix}.csv", deltas)
    save(f"comparison_targets{suffix}.csv", flat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*")
    parser.add_argument("--suffix", default="", help="Optional suffix, e.g. _pilot")
    args = parser.parse_args()
    run(args.methods, args.suffix)
