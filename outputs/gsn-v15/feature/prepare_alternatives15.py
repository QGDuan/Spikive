"""Isolated alternative grids. Same pretrained weights, no fitting to test views."""

from frozen15 import basis, dst, hd, here, load, scenes, sha, store, unit, v11
import torch.nn.functional as F
from PIL import Image
import numpy as np
from grid7 import plan
from table6 import read, write
import sys
import torch
from input5_geometry import workspace


def alt(t, sc, raw):
    if t == "sam1":
        path = v11 / f"models/up11/{sc}.npz"
        with np.load(path) as z:
            mu, W = torch.from_numpy(z["mE"]), torch.from_numpy(z["WE"])
    elif t == "sam2":
        return raw
    else:
        mu, W = basis(t, sc)
        if t == "radio":
            W = F.normalize(W, dim=1)
    x = torch.from_numpy(raw.astype("f4"))
    return unit((W @ (unit(x).flatten(1) - mu[:, None])).reshape(32, *x.shape[1:])).contiguous().numpy()


def basepath(t, sc, v):
    return dst / f"alternatives/{t}/{sc}/{v}.npy"


@torch.inference_mode()
def main(t, full=False):
    torch.set_num_threads(1)
    records = read(here / f"metrics/{t}_train_test.csv")
    known = {(r["scene"], int(r["view"])): r for r in records if r["subset"] == "train"}
    assert len(known) == 120
    if t.startswith("sam"):
        torch.cuda.set_per_process_memory_fraction(
            (6.3 if full else 3.6) * 1024**3 / torch.cuda.get_device_properties(0).total_memory
        )
        file, ref, m = load(t)
        assert hd(file) == ref
    out = []
    for sc in scenes:
        for v in plan[sc]["train"]:
            r = known[sc, v]
            q = basepath(t, sc, v)
            if t.startswith("sam"):
                with Image.open(workspace(sc) / "images_undistorted" / plan[sc]["files"][str(v)]) as im:
                    rgb = np.array(im.convert("RGB"))
                assert sha(rgb) == r["rgb"]
                fields = m(rgb, full=full and t == "sam1" and sc == "scan97" and v == 0)
                assert sha(fields["native"]) == r["native"] and sha(fields["encoder"]) == r["encoder"], (
                    t,
                    sc,
                    v,
                )
                raw = fields["encoder" if t == "sam1" else "native"]
            else:
                raw = np.load(dst / f"grids/{t}/{sc}/{v}.npy")
                assert sha(raw) == r["native"]
            projected = alt(t, sc, raw)
            assert len(projected) == 32 and np.isfinite(projected).all()
            store(q, projected.astype("f4"))
            out.append(
                dict(
                    scene=sc,
                    teacher=t,
                    view=v,
                    rgb=r["rgb"],
                    native=sha(raw),
                    projected=sha(projected.astype("f4")),
                    weight=r["weight"],
                    h=projected.shape[1],
                    w=projected.shape[2],
                    peakMiB=(int(torch.cuda.max_memory_reserved() / 2**20) if t.startswith("sam") else 0),
                )
            )
        print(t, sc, len(out), out[-1]["peakMiB"], flush=True)
    write(here / f"metrics/{t}_alternative.csv", out)


if __name__ == "__main__":
    main(sys.argv[1], "--full" in sys.argv)
