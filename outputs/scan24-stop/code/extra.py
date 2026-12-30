"""Supplementary checks, fixed before running front-wall clicks."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmark import Judge
from fit import Evidence, fit, gates
from pulse import Network
from select_val import criterion


def fixed12(obs):
    a = np.load(obs / "scene.npz")
    f = a["f"].copy()
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    n = len(f)
    ids = cKDTree(a["xyz"]).query(a["xyz"], k=13, workers=6)[1]
    ok = ids != np.arange(n)[:, None]
    nbr = ids[ok & (ok.cumsum(1) <= 12)].reshape(n, 12).astype("i4")
    score = np.stack(
        [np.einsum("ij,ij->i", f, f[nbr[:, k]]) for k in range(12)], 1
    ).ravel()
    return Network(
        np.arange(n + 1, dtype="i4") * 12,
        nbr.ravel(),
        np.zeros(n * 12, "f4"),
        np.full(n, -0.5, "f4"),
    ), score


def selfscale(ev):
    # A robust physical scale from the existing graph only. No extra KNN query.
    n = len(ev.net.Bn)
    z = np.full((n, 12), np.inf, "f4")
    row = ev.net.row
    z[ev.pre, np.arange(len(ev.pre)) - row[ev.pre]] = ev.dist
    z.sort(axis=1)
    r = z[np.arange(n), np.maximum(0, (np.diff(row) - 1) // 2)]
    r[~np.isfinite(r)] = np.median(ev.dist)
    return np.where(
        ev.ff >= 0.85,
        np.sqrt(r[ev.pre] * r[ev.net.dst]) / np.maximum(ev.dist, 1e-8),
        0.0,
    )


def validate(obs, root, out):
    main = json.loads((out / "selection.json").read_text())
    val = Judge(obs, 23, 43)
    params = {}
    history = {}

    def screen(name, net, s, levels):
        items = []
        for p in levels:
            d, _ = val.check(gates(net, s >= p))
            items.append(dict(param=p, score=criterion(d), **d))
        history[name] = items
        best = max(items, key=lambda v: v["score"])
        params[name] = best["param"]
        print(
            name,
            [(v["param"], round(v["IoU"], 4), v["leaks"]) for v in items],
            flush=True,
        )

    net, s = fixed12(obs)
    screen(
        "fixed12",
        net,
        s,
        [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 0.995, 0.999, 0.9999],
    )
    for kind in ["ray", "knn"]:
        ev = Evidence(root, kind)
        screen(
            kind + "_scale",
            ev.net,
            selfscale(ev),
            [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        )
        ev.score("votes")
        # Pick the conservative end of the near-optimal zero-leak interval. No test inputs.
        levels = json.loads((out / "validation.json").read_text())[kind + "_votes"]
        pick = max(levels, key=lambda item: item["score"])
        plateau = [
            item["param"]
            for item in levels
            if item["leaks"] == 0 and item["IoU"] >= pick["IoU"] - 0.015
        ]
        params[kind + "_safe"] = max(plateau) if plateau else pick["param"]
        for supervision in ["votes", "feature", "local"]:
            mask = ev.score(supervision) >= main[kind + "_" + supervision]
            for learn in ["B", "W", "BW"] if supervision == "votes" else ["BW"]:
                m, info = fit(ev.net, mask, learn)
                d, _ = val.check(m)
                k = f"{kind}_{supervision}_{learn}"
                print(
                    k,
                    d["IoU"],
                    d["leaks"],
                    info["exposed"],
                    info["missed"],
                    info["trace"][-1],
                    flush=True,
                )
                history[k] = dict(**d, fit=info)
    (out / "checks_val.json").write_text(json.dumps(history, indent=2) + "\n")
    (out / "frozen.json").write_text(json.dumps({**main, **params}, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    validate(*(Path(a) for a in sys.argv[1:]))
