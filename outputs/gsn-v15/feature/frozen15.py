"""Regenerate the four independent V14 adapters. Grids used for 2D diagnostics
are isolated under held/, never consulted by the field or GSN fitting jobs."""

from pathlib import Path
import os
import sys
import json
import hashlib
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import model7
from grid7 import plan
from input5_geometry import workspace
from table6 import read, write
from refine8 import guided, resize

root = Path(os.environ["OUT15"])
dst = Path(os.environ["FBASE"])
here = Path(__file__).resolve().parent
old = root / "gsn-v10"
v11 = root / "gsn-v11"
scenes = "scan97 scan24 room bonsai lounge horse garden truck".split()


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def hd(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for piece in iter(lambda: f.read(1024**2), b""):
            h.update(piece)
    return h.hexdigest()


def load(t):
    if t == "dinov3":
        import d311lift

        m = d311lift.load_teacher()
        return (
            d311lift.path,
            d311lift.digest,
            lambda im: {"native": m.extract(im)["native"].cpu().half().numpy()},
        )
    if t == "radio":
        import r4_extract as r4

        m = r4.load("v4h")
        return (
            r4.resolve("v4h"),
            r4.fetch.weights["v4h"][-1],
            lambda im: {"native": r4.feature(m, im, 1280)},
        )
    m = model7.load(t, "cuda")

    def run(im, full=False):
        blocks = []
        if t == "sam1" and full:
            for block in m.engine.model.image_encoder.blocks:
                if block.window_size == 0:
                    blocks.append((block.attn, block.attn.forward))
                    del block.attn.forward
        try:
            return {k: x.detach().cpu().float().numpy().astype("<f2") for k, x in m.extract(im).items()}
        finally:
            for a, b in blocks:
                a.forward = b

    ref = (
        "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"
        if t == "sam1"
        else "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
    )
    return m.checkpoint, ref, run


def basis(t, sc):
    if t == "sam1":
        return None, None
    path = {
        "sam2": root / f"gsn-v9/models/general9/local/{sc}_sam2.npz",
        "dinov3": v11 / f"metrics/d311_pca_{sc}.npz",
        "radio": v11 / f"models/r4basis/{sc}.npz",
    }[t]
    with np.load(path) as f:
        mu, W = f["mean"], f["W"]
        if t == "sam2":
            p = json.loads(path.with_suffix(".json").read_text())
            assert [r["view"] for r in p["frames"]] == plan[sc]["train"]
            assert sha(mu) == p["mean"] and sha(W) == p["projection"]
        else:
            assert f["views" if t == "dinov3" else "frames"].tolist() == plan[sc]["train"]
    return torch.from_numpy(mu), torch.from_numpy(W)


def unit(x):
    return F.normalize(x, dim=0)


def project(t, arrays, rgb, mu, W):
    f = torch.from_numpy(arrays["native"].astype("f4"))
    if t == "sam1":
        return f

    def p(x, idx):
        return (W[:, idx] @ (unit(x).flatten(1) - mu[idx, None])).reshape(32, *x.shape[1:])

    if t == "sam2":
        g = torch.from_numpy(arrays["encoder"].astype("f4"))
        z = p(f, slice(32)) + resize(p(g, slice(32, None)), f.shape[1:])
    elif t == "dinov3":
        z = guided(p(f, slice(None)), torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0)
    else:
        z = p(f, slice(None))
    return unit(z).contiguous()


def store(path, a):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        if isinstance(a, dict):
            np.savez(f, **a)
        else:
            np.save(f, a)
    tmp.replace(path)


@torch.inference_mode()
def extract(t, subsets, selection):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        6.3 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    file, ref, fn = load(t)
    h = hd(file)
    assert h == ref
    print(t, file, h, flush=True)
    met = here / "metrics"
    frames = {
        (r["scene"], int(r["view"])): r
        for r in read(v11 / "metrics" / ("d311_frames.csv" if t == "dinov3" else "r4_extract.csv"))
    }
    rows = []
    for subset in subsets:
        istrain = subset == "train"
        oldgrids = {
            (r["scene"], int(r["view"]), r["layer"]): r
            for r in read(root / f"gsn-features/metrics/grids_{t}.csv")
            if r["train"] == str(int(istrain))
        }
        for sc in selection:
            info = plan[sc]
            assert len(info["train"]) == 15 and set(info["train"]).isdisjoint(info["test"])
            mu, W = basis(t, sc)
            dest = (dst / "grids32" if istrain else dst / "held") / t / sc
            dest.mkdir(parents=True, exist_ok=True)
            for v in info[subset]:
                start = time.monotonic()
                with Image.open(workspace(sc) / "images_undistorted" / info["files"][str(v)]) as im:
                    rgb = np.array(im.convert("RGB"))
                oldr = oldgrids[sc, v, "native"]
                source = sha(rgb)
                assert source == oldr["source"]
                arrays = fn(rgb, full=float(oldr["peak"]) > 4096.0) if t.startswith("sam") else fn(rgb)
                assert all(a.dtype == np.float16 and np.isfinite(a).all() for a in arrays.values())
                h0 = sha(arrays["native"])
                e = sha(arrays["encoder"]) if "encoder" in arrays else ""
                if t.startswith("sam"):
                    assert h0 == oldr["checksum"] and e == oldgrids[sc, v, "encoder"]["checksum"], (
                        t,
                        sc,
                        v,
                        h0,
                        e,
                    )
                elif istrain:
                    assert h0 == frames[sc, v]["feature_fp16" if t == "dinov3" else "checksum"], (
                        t,
                        sc,
                        v,
                        h0,
                    )
                final = project(t, arrays, rgb, mu, W).numpy()
                assert final.shape[0] == 32 and np.isfinite(final).all()
                if istrain:
                    if not t.startswith("sam"):
                        store(dst / "grids" / t / sc / f"{v}.npy", arrays["native"])
                    store(dest / f"{v}.npy", final)
                else:
                    store(dest / f"{v}.npz", dict(arrays, grid=final, hw=rgb.shape[:2], view=v))
                rows.append(
                    dict(
                        scene=sc,
                        teacher=t,
                        subset=subset,
                        view=v,
                        base=str(file),
                        weight=h,
                        rgb=source,
                        native=h0,
                        encoder=e,
                        grid=sha(final),
                        valid_reference=int(istrain or t.startswith("sam")),
                        mean=sha(mu.numpy()) if mu is not None else "",
                        projection=sha(W.numpy()) if W is not None else "",
                        raw_channels=len(arrays["native"]),
                        raw_height=arrays["native"].shape[1],
                        raw_width=arrays["native"].shape[2],
                        H=final.shape[1],
                        W=final.shape[2],
                        height=rgb.shape[0],
                        width=rgb.shape[1],
                        reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
                        elapsed=time.monotonic() - start,
                    )
                )
            (dest / "READY").write_text(json.dumps(info[subset]))
            write(met / f"{t}_{'_'.join(subsets)}.csv", rows)
            print(
                t,
                sc,
                subset,
                len(rows),
                round(sum(r["elapsed"] for r in rows), 2),
                rows[-1]["reserved_mib"],
                flush=True,
            )
        if istrain:
            assert len(rows) == 15 * len(selection)


if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2].split(","), sys.argv[3:] or scenes)
