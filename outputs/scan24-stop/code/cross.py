"""One independent pair per new scene. Re-estimate local parameters, never retune the thresholds."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from benchmark import Judge
from binary import Graph
from dtu_scene import config
from evaluate import feature_hash, write_csv
from extra import fixed12
from fit import Evidence, fit, gates

HERE = Path(__file__).resolve().parent


def interiors(poly, shape):
    if len(poly) == 4:
        for u, v in [
            [0.5, 0.5],
            [0.24, 0.24],
            [0.76, 0.24],
            [0.24, 0.76],
            [0.76, 0.76],
        ]:
            yield np.rint(
                (poly[0] * (1 - u) + poly[1] * u) * (1 - v)
                + (poly[3] * (1 - u) + poly[2] * u) * v
            ).astype(int)
    else:
        # For nonquadrilateral targets sample an interior center and four interior quadrant points.
        mask = np.zeros(shape, "u1")
        cv2.fillPoly(mask, [poly], 1)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        y, x = np.nonzero(dist >= 0.35 * dist.max())
        for u, v in [
            [0.5, 0.5],
            [0.24, 0.24],
            [0.76, 0.24],
            [0.24, 0.76],
            [0.76, 0.76],
        ]:
            score = ((x - np.quantile(x, u)) / max(1, np.ptp(x))) ** 2 + (
                (y - np.quantile(y, v)) / max(1, np.ptp(y))
            ) ** 2
            best = np.argmin(score)
            yield x[best], y[best]


class ExtraJudge(Judge):
    def __init__(self, r, meta):
        self.cfg = config(r / "config.json")
        self.src, self.dst = meta["pair"]
        self.cam = None
        masks = json.loads((HERE / "labels" / f"{r.name}.json").read_text())
        ids = np.load(r / "obs" / f"pick{self.src}.npz")["ids"]
        self.pick = np.load(r / "obs" / f"pick{self.dst}.npz")["ids"]
        self.labels = np.zeros(self.pick.shape, "i4")
        self.q = []
        self.cover = 0
        for i, (a, b) in enumerate(
            zip(masks[str(self.src)], masks[str(self.dst)], strict=True), 1
        ):
            poly = np.array(a, "i4").reshape(-1, 2)
            area = np.zeros(self.labels.shape, "u1")
            cv2.fillPoly(area, [np.array(b, "i4").reshape(-1, 2)], 1)
            assert np.all(self.labels[area > 0] == 0), ("overlap", r.name, i)
            self.labels[area > 0] = i
            for k, (x, y) in enumerate(interiors(poly, ids.shape)):
                assert cv2.pointPolygonTest(poly, (int(x), int(y)), False) > 0
                s = int(ids[y, x])
                self.q.append(
                    dict(
                        src=self.src,
                        view=self.dst,
                        window=i,
                        point=k,
                        x=int(x),
                        y=int(y),
                        seed=s,
                    )
                )

    def ceiling(self):
        import torch

        self.setup()
        with torch.no_grad():
            col = torch.ones((self.m.get_xyz.shape[0], 3), device="cuda")
            hit = (
                self.draw(self.cam, self.m, self.pipe, self.bg, override_color=col)[
                    "render"
                ][0]
                .cpu()
                .numpy()
                >= 0.5
            )
        return float(
            np.mean(
                [hit[self.labels == i].mean() for i in range(1, self.labels.max() + 1)]
            )
        )


def test(r, out, params):
    meta = json.loads((r / "meta.json").read_text())
    a = ExtraJudge(r, meta)
    meta["nclicks"] = len(a.q)
    meta["no_pick"] = sum(q["seed"] < 0 for q in a.q)
    meta["upper_recall"] = a.ceiling()
    print(r.name, meta["nclicks"], meta["no_pick"], meta["upper_recall"], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "source.npz", ids=np.load(r / "obs" / f"pick{a.src}.npz")["ids"]
    )
    scores = {}
    rows = []

    def measure(label, net, hops=None):
        d, z = a.check(net, hops, save=out / (label + ".npz"))
        d.update(
            empty=sum(x["selected_px"] == 0 for x in z),
            below50=sum(x["iou"] < 0.5 for x in z),
        )
        scores[label] = d
        rows.extend(dict(scene=r.name, method=label, **q) for q in z)
        print(
            label, round(d["IoU"], 4), d["leaks"], d["empty"], d["clean50"], flush=True
        )

    fixed, v = fixed12(r / "obs")
    measure("fixed12", gates(fixed, v >= params["fixed12"]))
    measure("fixed12_085", gates(fixed, v >= 0.85))
    for kind in ["knn", "ray"]:
        ev = Evidence(r / "data", kind)
        measure(kind + "_hops", ev.net, params[kind + "_hops"])
        measure(kind + "_feature", gates(ev.net, ev.ff >= params[kind + "_feature"]))
        for label, mode in [("views", "views"), ("votes", "votes"), ("safe", "votes")]:
            k = kind + "_" + label
            good = ev.score(mode) >= params[k]
            m = gates(ev.net, good)
            measure(k, m)
            if label == "safe":
                g = Graph.compile(m)
                scores[k]["dead_fraction"] = float(np.mean(np.diff(g.row) == 0))
                g.save(out / (k + "_graph.npz"))
                trained, inf = fit(ev.net, good, "BW")
                measure(k + "_BW", trained)
                scores[k + "_BW"]["exposed"] = inf["exposed"]
                scores[k + "_BW"]["missed_positive"] = inf["missed"]
    meta["sha256_eval"] = feature_hash(r / "obs")
    assert meta["sha256_eval"] == meta["sha256_before"]
    write_csv(out / "clicks.csv", rows)
    (out / "metrics.json").write_text(
        json.dumps(dict(metadata=meta, metrics=scores), indent=2) + "\n"
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    params = json.loads(Path(sys.argv[2]).read_text())
    for scene in sys.argv[3:]:
        test(base / scene, base / scene / "result", params)
