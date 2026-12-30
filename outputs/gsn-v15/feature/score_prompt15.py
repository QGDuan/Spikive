"""No 3D-facing output. This process reads masks after prediction lock."""

from prompt15 import base
from pathlib import Path
import numpy as np
from common15 import queries, read, savecsv, sha, truth
import sys
import cv2

cv2.setNumThreads(1)


def edge(m, d=1):
    return m & ~cv2.erode(
        m.astype("u1"), np.ones((3, 3), "u1"), iterations=d, borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)


def grow(m):
    return cv2.dilate(m.astype("u1"), np.ones((3, 3), "u1"), iterations=2).astype(bool)


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def score(t):
    manifest = read(Path(f"metrics/{t}_prompt_proof.csv"))
    assert sum(int(r["n"]) for r in manifest) == 702
    results = []
    for m in manifest:
        sc = m["scene"]
        v = int(m["view"])
        qs = [r for r in queries(sc) if r["src"] == v]
        with np.load(base / t / f"{sc}_{v}.npz") as z:
            assert (
                sha(z["masks"]) == m["responses"]
                and sha(z["scores"]) == m["quality"]
                and sha(z["top"]) == m["top"]
            )
            assert np.array_equal(z["q"], [r["q"] for r in qs]) and np.array_equal(
                z["top"], z["scores"].argmax(1)
            )
            masks = np.unpackbits(z["masks"], axis=-1, count=int(z["width"])).astype(bool)
            for query, k, p, s in zip(qs, z["top"], masks, z["scores"], strict=True):
                gt = truth(sc, query["idx"], v)
                assert p.shape[1:] == gt.shape
                d = max(1, round(0.02 * np.hypot(*gt.shape)))
                y = p[k]
                scores = [float(iou(x, gt)) for x in p]
                ee, gg = edge(y), edge(gt)
                ep = (ee & grow(gg)).sum() / max(1, ee.sum())
                er = (gg & grow(ee)).sum() / max(1, gg.sum())
                tp = (y & gt).sum()
                results.append(
                    dict(
                        **query,
                        teacher=t,
                        native=sha(y),
                        best_score=int(k),
                        best_gt=int(np.argmax(scores)),
                        iou=scores[k],
                        oracle3=max(scores),
                        boundary=iou(edge(y, d), edge(gt, d)),
                        bF1=2 * ep * er / max(1e-9, ep + er),
                        precision=tp / max(1, y.sum()),
                        recall=tp / gt.sum(),
                        pred_pixels=y.sum(),
                        gt_pixels=gt.sum(),
                        retained=int(y[query["y"], query["x"]]),
                        iou0=scores[0],
                        iou1=scores[1],
                        iou2=scores[2],
                        s0=s[0],
                        s1=s[1],
                        s2=s[2],
                    )
                )
    savecsv(Path(f"metrics/{t}_prompt_views.csv"), results)
    for fam in ("historical", "fresh"):
        r = [x for x in results if x["split"] == fam and x["direction"] == "A" and x["size"] != "dtu"]
        assert len(r) == 215
        print(
            t,
            fam,
            len(r),
            *(round(np.mean([v[k] for v in r]) * 100, 2) for k in ("iou", "boundary", "bF1", "oracle3")),
        )


if __name__ == "__main__":
    score(sys.argv[1])
