"""Exploratory. Fixed cutoffs from side-wall calibration. Compare a learned local bias and a non-relaying boundary."""

import json
import sys
from pathlib import Path

import numpy as np

from benchmark import Judge, describe
from binary import Graph
from cross import ExtraJudge
from evaluate import write_csv
from fit import Evidence, gates
from native import FastGraph


class Rim:
    """Only the strong core expands. A weak arrival can activate its endpoint, never trigger transmission."""

    def __init__(self, strong, weak):
        self.core = FastGraph(Graph.compile(strong))
        self.rim = Graph.compile(weak)

    def click(self, seed, hops=None):
        assert hops is None
        ids, ends, reads = self.core.click(seed)
        off = self.rim.row[ids]
        n = self.rim.row[ids + 1] - off
        tot = int(n.sum())
        if tot:
            edge = np.arange(tot) + np.repeat(off - (np.cumsum(n) - n), n)
            border = np.setdiff1d(self.rim.dst[edge], ids)
            if len(border):
                ids = np.concatenate([ids, border])
                ends = np.r_[ends, len(ids)]
        return ids, ends, reads + tot


def calibrate(ev, p, lo, hi):
    # Projection of the desired high threshold onto each receiving cell's coverage constraint.
    # If there's no admissible input, lowering further is forbidden.
    best = np.zeros(len(ev.net.Bn), "f4")
    np.maximum.at(best, ev.net.dst, p)
    threshold = np.clip(best, lo, hi)
    return threshold, gates(ev.net, p >= threshold[ev.net.dst])


def check(r, out, params):
    out.mkdir(exist_ok=True, parents=True)
    if r.name == "scan24":
        data = r.parent / "data"
        tasks = [Judge(r.parent / "obs", s, d, "test") for s, d in [(23, 43), (25, 42)]]
    else:
        data = r / "data"
        tasks = [ExtraJudge(r, json.loads((r / "meta.json").read_text()))]
    scores = {}
    rows = []
    for kind in ["ray", "knn"]:
        lo = params[kind + "_votes"]
        hi = params[kind + "_safe"]
        ev = Evidence(data, kind)
        p = ev.score("votes")
        strong = gates(ev.net, p >= hi)
        weak = gates(ev.net, (p >= lo) & (p < hi))
        threshold, adaptive = calibrate(ev, p, lo, hi)
        for tag, net, decoder in [
            ("adaptive", adaptive, None),
            ("rim", strong, Rim(strong, weak)),
        ]:
            k = kind + "_" + tag
            case = []
            for a in tasks:
                _, z = a.check(net, decoder=decoder, save=out / f"{k}_{a.src}.npz")
                case += z
            d = describe(case, case)
            d["empty"] = sum(q["selected_px"] == 0 for q in case)
            d["below50"] = sum(q["iou"] < 0.5 for q in case)
            scores[k] = d
            print(
                r.name,
                k,
                round(d["IoU"], 4),
                d["leaks"],
                d["leaks10"],
                d["empty"],
                d["clean50"],
                flush=True,
            )
            rows.extend(dict(method=k, **q) for q in case)
    write_csv(out / "clicks.csv", rows)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    params = json.loads((root / "scores" / "frozen.json").read_text())
    for n in sys.argv[2:]:
        r = root / "scan24" if n == "scan24" else root / "more" / n
        check(r, root / "explore" / n, params)
