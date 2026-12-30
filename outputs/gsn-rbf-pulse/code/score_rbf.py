"""Replay frozen clicks as causal 3D queries and evaluate by Gaussian rendering.

USAGE
  python score_rbf.py --baselines --save
  python score_rbf.py candidateA candidateB --save
  python score_rbf.py --audit-packed
  python compare_rbf.py candidateA candidateB

All submitted decoders see only a clicked GS id. A missing pick (-1) counts as
an empty prediction, not a discarded row. The same returned 3D IDs are rendered
into every scored camera. B-clicks are additional probes, not unseen objects.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import re

import numpy as np
import torch

from common import PAIRS, ROOT as OLD, Renderer, engine, entries, getimage, score, second
from test_scene import setup_device
from test_dtu import mask, refs
from bench import FastReadout, fnv, native
from neural import pick, weights
from emit import Emitter

OUT = Path(__file__).resolve().parents[1]
RUN = OUT.parents[1] / "work/interactive"
SYN = OUT.parent / "gsn-synapse"
LAB = OUT.parent / "gsn-lab"
METRICS = OUT / "metrics"
BASELINES = ("knn", "near", "pulse", "L2", "check", "global", "near_gate", "pulse_gate")
SCENES = ("scan97", "scan24", *PAIRS)


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def key(row):
    return (row["scene"], int(row["idx"]), row.get("direction", "A"),
            int(row.get("click", 0)), int(row["view"]), row["method"])


def archive():
    # Source-of-truth scores independently produced by the three earlier pipelines.
    out = {}
    for folder, file, methods in [
        (LAB, "final", {"pulse", "near", "global", "pulse_gate", "near_gate"}),
        (LAB, "final_dtu", {"pulse", "near", "global", "pulse_gate", "near_gate"}),
        (OLD, "clicks", {"knn"}), (OLD, "dtu_pulse", {"knn"}),
        (SYN, "spatial", {"L2"}), (SYN, "check", {"check"}),
    ]:
        for row in read(folder / "metrics" / f"{file}.csv"):
            if row["method"] not in methods:
                continue
            if "view" not in row:
                row["view"] = row.get("src", PAIRS[row["scene"]][0])
            out[key(row)] = row
            if row.get("cross"):
                alt = dict(view=row["dst"], iou=row["cross"], seed=row["seed"],
                           n=row["n"], hash=row["hash"])
                out[key({**row, **alt})] = alt
    return out


def cases(forward_only):
    # Use the same click coordinates and seed IDs, never the archived predictions.
    items = read(LAB / "metrics/final.csv") + read(LAB / "metrics/final_dtu.csv")
    for z in items:
        if z["method"] != "pulse" or int(z.get("view", 23)) != 23:
            continue
        if forward_only and z.get("direction", "A") != "A":
            continue
        yield dict(scene=z["scene"], direction=z.get("direction", "A"), idx=int(z["idx"]),
                   click=int(z.get("click", 0)), src=int(z.get("src", 23)),
                   x=int(z["x"]), y=int(z["y"]), seed=int(z["seed"]))


def ground_truth(path, renderer):
    """Return labels keyed by object index, then viewer camera in native pixels."""
    if path.name in PAIRS:
        a, b = PAIRS[path.name]
        other = second(path)
        for info, v, _ in entries(path):
            i = info["idx"]
            maps = {a: (v, None)}
            if i in other:
                maps[b] = other[i], None
            yield (info["name"], info["size"], info["env"], maps)
    else:
        can = path.name == "scan97"
        panes = json.loads((OLD / "code/panes.json").read_text())["test"]
        for i in range(1 if can else 16):
            maps = {}
            for t in ([23, 43, 1, 14] if can else [23, 43]):
                shape = renderer.v[t][2], renderer.v[t][1]
                if can:
                    _, v, both = refs(t, shape)
                    maps[t] = v, both & ~v
                else:
                    p = panes[str(t)]
                    v = mask(shape, p[i])
                    maps[t] = (v, np.logical_or.reduce(
                        [mask(shape, a) for j, a in enumerate(p) if i != j]))
            yield ("上罐" if can else f"窗 {i + 1:02}", "dtu", "dtu", maps)


class Suite:
    def __init__(self, path, methods, fn):
        sc = path.name
        self.methods = set(methods)
        self.graphs = {}
        for tag, stem in [("pulse", "ray"), ("near", "near")]:
            if {tag, tag + "_gate"} & self.methods or (tag == "pulse" and "check" in methods):
                self.graphs[tag] = engine(path / f"extended/{stem}_instant_snn.npz")
        if "knn" in self.methods:
            self.graphs["knn"] = engine(path / "models/knn.npz")
        self.table = None
        if {"global", "near_gate", "pulse_gate"} & self.methods:
            self.table = FastReadout(sc, fn)
            models = json.loads((LAB / "metrics/gates.json").read_text())
            self.pars = {tag: weights(models, tag, sc) for tag in ("pulse", "near")}
        self.sh = self.trust = None
        if {"L2", "check"} & self.methods:
            self.sh = Emitter(sc)
        if "check" in self.methods:
            self.trust = np.load(SYN / f"models/{sc}_trust.npy")
        for tag in self.methods.difference(BASELINES):
            from rbf_engine import Packed
            from relay_engine import TESTS, Relay
            from focus_engine import Focus, OPTIONS
            if tag=='carry':
                net=Packed(OUT/f'models/{sc}_rbf.bin')
                net.run=net.run.persist
                self.graphs[tag]=net
            elif tag in TESTS:self.graphs[tag]=Relay(sc,*TESTS[tag])
            elif tag in OPTIONS:self.graphs[tag]=Focus(sc,*OPTIONS[tag])
            else:self.graphs[tag]=Packed(OUT / f"models/{sc}_{tag}.bin")

    def decode(self, seed):
        if seed == -1:
            return {m: (np.empty(0, "i4"), [], 0) for m in self.methods}
        values = {tag: g.click(seed) for tag, g in self.graphs.items()}
        if self.table:
            gg = self.table.predict(seed)
            values["global"] = np.flatnonzero(gg[0]).astype("i4"), None, None
            for tag in ("pulse", "near"):
                if tag + "_gate" in self.methods:
                    chosen = pick(values[tag][0], gg, self.pars[tag])[0]
                    values[tag + "_gate"] = chosen, None, None
        if self.sh:
            values["L2"] = self.sh.query(seed), None, None
            if self.trust is not None:
                values["check"] = values["L2" if self.trust[seed] / 255 >= .7 else "pulse"]
        return {m: values[m] for m in self.methods}


def snapshot(folder, z, view, rgb, gt, neg, predictions):
    """One lossless archive per forward center/view. Repeated runs add methods."""
    dest = folder / f"{z['scene']}_{z['idx']}_{view}.npz"
    info = dict(rgb=rgb, gt=gt, neg=neg if neg is not None else np.zeros_like(gt),
                xy=np.array([z["x"], z["y"]]), seed=z["seed"], src=z["src"])
    if dest.exists():
        with np.load(dest) as prev:
            for k in prev.files:
                if k in info:
                    assert np.array_equal(info[k], prev[k]), (dest, k, "metadata drift")
                elif k not in predictions:
                    info[k] = prev[k]
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **info, **predictions)
    temp.replace(dest)


def verify(row, archived):
    old = archived.get(key(row))
    if old is None:
        return None
    assert int(old["seed"]) == row["seed"]
    assert int(old.get("n", old.get("selected"))) == row["n"], (row, old)
    if "hash" in old:
        assert int(old["hash"]) == row["hash"], (row, old)
    for field in ("iou", "precision", "recall", "px", "fp", "fn", "bleed"):
        if old.get(field, "") != "":
            assert abs(float(old[field]) - row[field]) < 1e-12, (field, row, old)
    return abs(float(old["iou"]) - row["iou"])


def audit_packed(run):
    """Quantization check on the same graph. Compare sets per tick, not queue order."""
    from rbf_engine import Packed

    tests = list(cases(False))
    rows = []
    for sc in SCENES:
        original = engine(run / f"scenes/{sc}/extended/ray_instant_snn.npz")
        packed = Packed(OUT / f"models/{sc}_oldpack.bin")
        net = original.net
        assert packed.n == len(net.Bn)
        for z in tests:
            if z["scene"] != sc or z["seed"] < 0:
                continue
            a, wa, ra = original.click(z["seed"])
            b, wb, rb = packed.click(z["seed"])
            ta, tb = np.full(packed.n, -1, "i4"), np.full(packed.n, -1, "i4")
            ta[a] = np.repeat(np.arange(len(wa)), np.diff(np.r_[0, wa]))
            tb[b] = np.repeat(np.arange(len(wb)), np.diff(np.r_[0, wb]))
            changed = np.flatnonzero(ta != tb)
            info = dict(tick="", receiver="", float_ratio="", code_sum="", denominator="")
            if len(changed):
                # At the first discrepancy both inputs still see the same preceding wave.
                first = np.minimum(np.where(ta[changed] < 0, packed.n, ta[changed]),
                                   np.where(tb[changed] < 0, packed.n, tb[changed]))
                t = int(first.min())
                j = int(changed[first.argmin()])
                e = np.flatnonzero(net.dst == j)
                src = np.searchsorted(net.row, e, side="right") - 1
                ratio = net.W[e[ta[src] == t-1]].sum(dtype="f8") / -float(net.Bn[j])
                d = np.flatnonzero((packed.edge >> 12) == j)
                src = np.searchsorted(packed.row, d, side="right") - 1
                code = int((packed.edge[d[tb[src] == t-1]] & 4095).sum())
                assert (ratio >= 1) != (code >= 4095)
                info.update(tick=t, receiver=j, float_ratio=ratio, code_sum=code, denominator=4095)
            rows.append(dict(**z, original_n=len(a), packed_n=len(b),
                             diff_ids=int(np.sum((ta >= 0) != (tb >= 0))),
                             diff_ticks=len(changed), same_hash=fnv(a) == fnv(b),
                             original_reads=ra, packed_reads=rb, **info))
    save(METRICS / "baseline_check_packed.csv", rows)
    print("Mapped clicks", len(rows), "matched final sets", sum(z["diff_ids"] == 0 for z in rows),
          "matched all waves", sum(z["diff_ticks"] == 0 for z in rows))


def evaluate_scene(run, sc, cases_, methods, save_folder, archive_, native_fn, factory=Suite):
    path = run / "scenes" / sc
    renderer = Renderer(path)
    targets = list(ground_truth(path, renderer))
    nets = factory(path, methods, native_fn)
    local = set(np.load(path / "data/observations.npz")["views"].tolist())
    pixels = {src: np.load(path / f"obs/pick{src}.npz")["ids"] for src in {z["src"] for z in cases_}}
    photos = {}
    for z in cases_:
        name, size, env, gt = targets[z["idx"]]
        seed = z["seed"]
        assert int(pixels[z["src"]][z["y"], z["x"]]) == seed, (z, "stale click")
        decoded = nets.decode(seed)
        meta = {}
        for tag, (ids, ends, reads) in decoded.items():
            assert seed < 0 or (0 <= ids.min() <= ids.max() < len(renderer.rgb)
                                and seed in ids and len(np.unique(ids)) == len(ids)), (z, tag)
            if ends is not None and len(ends):
                assert ends[-1] == len(ids) and np.all(np.diff(ends) > 0)
            meta[tag] = dict(method=tag, n=len(ids), hash=fnv(ids),
                             waves="" if ends is None else len(ends), reads="" if reads is None else int(reads))
        for t, (v, neg) in gt.items():
            center = save_folder and z["direction"] == "A" and z["click"] == 0
            preds = {}
            for tag in methods:
                h = renderer.mask(t, decoded[tag][0])
                row = dict(**z, name=name, size=size, env=env, view=t, source=t == z["src"],
                           local_view=t in local, **meta[tag], gt_px=int(v.sum()),
                           bleed=int((h & neg).sum()) if neg is not None else "", **score(h, v))
                if center:
                    preds[tag] = h
                yield row, verify(row, archive_)
            if center:
                if t not in photos:
                    photos[t] = getimage(path, t)
                assert photos[t].shape[:2] == v.shape
                snapshot(save_folder, z, t, photos[t], v, neg, preds)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--audit-packed", action="store_true", help="Audit float pulse vs oldpack on CPU")
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    methods = list(dict.fromkeys([*(BASELINES if args.baselines else ()), *args.methods]))
    METRICS.mkdir(exist_ok=True)
    if args.audit_packed:
        audit_packed(args.run)
        if not methods:
            return
    if not methods or not all(re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]*", m) for m in methods):
        parser.error("Supply --baselines or one or more model names")
    folder = args.run / "rbf/evaluation" if args.save else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    driver = setup_device()
    native_fn = native() if set(methods).intersection({"global", "near_gate", "pulse_gate"}) else None
    rows = {m: [] for m in methods}
    errors = {m: [] for m in methods}
    tests = list(cases(args.forward_only))
    old = archive()
    for sc in SCENES:
        items = [z for z in tests if z["scene"] == sc]
        for row, delta in evaluate_scene(args.run, sc, items, methods, folder, old, native_fn):
            rows[row["method"]].append(row)
            if delta is not None:
                errors[row["method"]].append(delta)
        print(sc, len(items), "seeds", len(rows[methods[0]]), "cumulative views per method", flush=True)
        gc.collect()
    checks = []
    for tag, values in rows.items():
        assert len(values) == len({key(v) for v in values}) == (421 if args.forward_only else 761)
        if tag in BASELINES:
            expect = sum(k[-1] == tag and (not args.forward_only or k[2] == "A") for k in old)
            assert len(errors[tag]) == expect > 0
            checks.append(dict(method=tag, rendered=len(values), matched=expect, max_abs_iou=max(errors[tag])))
        save(METRICS / f"scores_{tag}.csv", values)
        central = [z["iou"] for z in values if z["source"] and z["click"] == 0
                   and z["direction"] == "A" and z["size"] != "dtu"]
        assert len(central) == 43
        print(tag, "A/43", round(np.mean(central), 6), "archived pairs checked", len(errors[tag]))
    if args.baselines:
        save(METRICS / "baseline_check.csv", checks)


if __name__ == "__main__":
    main()
