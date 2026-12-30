"""Training observations and evaluation pick maps for the exact same FHGS PLY."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dtu_scene import build, config, inputs, render
from teacher import VIEWS

HERE = Path(__file__).resolve().parent
EVAL = [23, 25, 42, 43]


def generate(folder, c=None, train=VIEWS, evaluation=EVAL):
    assert not set(evaluation) & set(train)
    if c is None:
        c = config(HERE / "dtu24.json")
    folder.mkdir(parents=True, exist_ok=True)
    scene, f, views = inputs(c)
    n = len(f)
    np.savez(folder / "scene.npz", xyz=scene[0], f=f)
    fun = build(folder)
    lookup = {int(Path(v[0]).stem): v for v in views}

    def frame(ix):
        if ix in evaluation:
            pick, best, _ = render(fun, scene, lookup[ix], 1, False)
            np.savez_compressed(folder / f"pick{ix}.npz", ids=pick, best=best)
            return
        # Never use the evaluation frames here.
        path = folder / f"fr{ix}.npz"
        if path.exists():
            return
        w, h = lookup[ix][1:3]
        step = 2
        ids, wt, rows = render(fun, scene, lookup[ix], step, True)
        rows = rows[rows["w"] > 0.0005]
        node = rows["id"]
        weight = rows["w"]
        peak = np.zeros(n, "f4")
        np.maximum.at(peak, node, weight)
        mask = weight == peak[node]
        pixels = np.zeros(n, "i4")
        pixels[node[mask]] = rows["pix"][mask]
        total = np.bincount(node, weights=weight, minlength=n)
        del rows, weight, node
        ys, xs = np.divmod(pixels, ids.shape[1])
        x, y = xs * step + 1, ys * step + 1
        feat = torch.load(
            c["workspace"] / f"semantics/{ix:04d}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert tuple(feat.shape) == (32, h, w)
        vec = feat[:, y, x].t().contiguous()
        f2 = torch.nn.functional.normalize(vec, dim=1).half().numpy()
        f2[peak == 0] = 0
        np.savez(path, y=y, x=x, peak=peak, total=total.astype("f4"), f=f2)
        print(ix, int((peak > 0.01).sum()), flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(frame, evaluation + train))


if __name__ == "__main__":
    import sys

    generate(Path(sys.argv[1]))
