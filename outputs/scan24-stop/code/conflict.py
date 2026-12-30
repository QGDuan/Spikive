"""Post-hoc ablation across all scenes. No inference-time representative or mask lookup."""

import ctypes as ct
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchmark import Judge, describe
from binary import Graph
from cross import ExtraJudge
from evaluate import write_csv
from fit import Evidence, gates
from native import ptr


def build():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "conflict.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-fPIC",
                "-std=c++17",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        f = ct.CDLL(str(so)).conflicts
        f.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5
        f.restype = ct.c_int
        return f


def prune(fn, ev, labels, conf, score, level):
    edge = np.flatnonzero(score >= level)
    # Ascending order of original edge IDs breaks ties.
    edge = edge[np.argsort(-score[edge], kind="stable")]
    src = np.ascontiguousarray(ev.pre[edge], dtype="i4")
    dst = np.ascontiguousarray(ev.net.dst[edge], dtype="i4")
    n, v = labels.shape
    comp = np.empty(n, "i4")
    assert n == len(ev.net.Bn) and labels.shape == conf.shape
    refused = fn(n, v, len(src), ptr(src), ptr(dst), ptr(labels), ptr(conf), ptr(comp))
    allow = (score >= level) & (comp[ev.pre] == comp[ev.net.dst])
    return gates(ev.net, allow), dict(
        denied_checks=refused, removed=int(len(src) - allow.sum())
    )


def check(fn, root, name, par):
    r = root / "more" / name
    out = root / "conflict" / name
    out.mkdir(parents=True, exist_ok=True)
    if name == "scan24":
        r = root
        jobs = [Judge(r / "obs", s, d, "test") for s, d in [(23, 43), (25, 42)]]
    else:
        jobs = [ExtraJudge(r, json.loads((r / "meta.json").read_text()))]
    obs = np.load(r / "data" / "observations.npz")
    labels = np.ascontiguousarray(obs["labels"].T, dtype="i4")
    conf = np.ascontiguousarray(obs["conf"].T, dtype="f4")
    stats = {}
    rows = []
    for kind in ["ray", "knn"]:
        ev = Evidence(r / "data", kind)
        score = ev.score("votes")
        for rule in ["safe", "votes"]:
            level = par[kind + "_" + rule]
            label = kind + ("_check" if rule == "safe" else "_check65")
            model, d = prune(fn, ev, labels, conf, score, level)
            z = []
            for job in jobs:
                _, q = job.check(model, save=out / f"{label}_{job.src}.npz")
                z += q
            d.update(describe(z, z), empty=sum(x["selected_px"] == 0 for x in z))
            if rule == "safe":
                Graph.compile(model).save(out / f"{label}_graph.npz")
            print(
                name,
                label,
                round(d["IoU"], 4),
                d["leaks"],
                d["leaks10"],
                d["empty"],
                d["clean50"],
                d["removed"],
                flush=True,
            )
            stats[label] = d
            rows.extend(dict(method=label, **q) for q in z)
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    write_csv(out / "clicks.csv", rows)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    params = json.loads((src / "scores" / "frozen.json").read_text())
    fun = build()
    for k in sys.argv[2:]:
        check(fun, src, k, params)
