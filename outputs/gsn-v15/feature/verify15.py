"""Independent file-by-file proof of replay of the old GSN teacher stimuli."""

from pathlib import Path
import hashlib
import os
import numpy as np
from table6 import read, write

F = Path(os.environ["FBASE"])
V = Path(os.environ["OUT15"]) / "gsn-v12"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def verify():
    refs = read(V / "metrics/training_views.csv")
    assert len(refs) == 480
    evidence = []
    models = ["sam1", "sam2", "dinov3", "radio"]
    grids = {
        (t, r["scene"], int(r["view"])): r
        for t in models
        for r in read(Path("metrics") / f"{t}_train_test.csv")
        if r["subset"] == "train"
    }
    assert len(grids) == 480
    for row in refs:
        t, s, v = row["teacher"], row["scene"], int(row["camera"])
        g = grids[t, s, v]
        assert digest(np.load(F / f"grids32/{t}/{s}/{v}.npy")) == g["grid"]
        if t.startswith("sam"):
            p = F / f"stim/{t}/{s}/{v}.npz"
            if not p.exists():
                continue
            with np.load(p) as a:
                h, w = a["shape"]
                H, W = [int(k * 1024 / max(h, w) + 0.5) for k in (h, w)]
                xy = (
                    np.stack(np.meshgrid(np.arange(16, W, 32), np.arange(16, H, 32)), axis=-1)
                    .reshape(-1, 2)
                    .astype("f4")
                    / 4
                )
                assert np.array_equal(xy, a["xy"])
                sig = digest(a["signal"])
                source = str(a["rgb"])
                feat = str(a["encoder"])
                n = len(xy)
        else:
            a = np.load(F / f"grids/{t}/{s}/{v}.npy")
            sig = ""
            source = g["rgb"]
            feat = digest(a)
            n = int(np.prod(a.shape[-2:]))
        evidence.append(
            dict(
                teacher=t,
                scene=s,
                view=v,
                rgb=source == row["raw"] == g["rgb"],
                encoder=feat == row["encoder"],
                count=n == int(row["n"]),
                signal=sig == row["matched_sig"],
                n=n,
                actual_sha=sig or feat,
            )
        )
    print("completed", len(evidence))
    for t in models:
        rows = [r for r in evidence if r["teacher"] == t]
        print(
            t,
            len(rows),
            sum(x["n"] for x in rows),
            "failures",
            {k: sum(not x[k] for x in rows) for k in ("rgb", "encoder", "count", "signal")},
        )
    if len(evidence) == 480:
        write(Path("metrics/verified15.csv"), evidence)
        assert all(x[k] for x in evidence for k in ("rgb", "encoder", "count", "signal"))


if __name__ == "__main__":
    verify()
