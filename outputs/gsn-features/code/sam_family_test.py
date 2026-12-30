"""Quick local real-image check. SAM3 requires a separately authorized path."""
import os
import json
import hashlib
import argparse
from pathlib import Path
import time

from PIL import Image
import numpy as np
import torch
from sam_family import load


def run(name, path, device):
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB"))
    begin = time.monotonic()
    adapter = load(name, device=device)
    print("model loaded", adapter.checkpoint, time.monotonic()-begin, flush=True)
    assert not adapter.model.training and not any(p.requires_grad for p in adapter.model.parameters())
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    results = []
    for k in range(2):
        start = time.monotonic()
        result = adapter.extract(rgb)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        print("extract", k, elapsed, flush=True)
        assert set(result)=={"native","encoder"}
        for key, x in result.items():
            assert x.ndim==3 and x.dtype==torch.float32 and torch.isfinite(x).all()
            assert not x.requires_grad and x.std()>0
            print(key, tuple(x.shape), float(x.mean()), float(x.std()))
        assert result["native"].shape[0]==32 and result["encoder"].shape[0]==256
        assert result["native"].shape[1:]==tuple(x*4 for x in result["encoder"].shape[1:])
        if name=="sam2":
            assert result["native"].shape[1:]==(256,256)
            assert adapter.predictor._features is None
        results.append(result)
    for key in results[0]:
        torch.testing.assert_close(results[0][key], results[1][key])
    if device.startswith("cuda"):
        print("peak MiB",torch.cuda.max_memory_allocated()/2**20)
    print("OK", name, rgb.shape, device)


def verify_cache(name):
    from input5_geometry import workspace
    from model7 import ROOT, TMP
    path = TMP / "grids" / name
    plan = json.loads((ROOT/"plan.json").read_text())
    times, memory = [], []
    summary = {}
    for scene, conf in plan.items():
        file = workspace(scene)/"images_undistorted"
        train, test = conf["train"], conf["test"]
        assert not set(train).intersection(test)
        for v in train+test:
            with Image.open(file/conf["files"][str(v)]) as im:
                rgb = np.array(im.convert("RGB"))
            with np.load(path/scene/f"{v}.npz", allow_pickle=False) as packed:
                assert packed["sha"].item()==hashlib.sha256(rgb).hexdigest()
                assert list(packed["rgb"])==list(rgb.shape)
                for kind, grid in [("encoder",(256,64,64)),("native",(32,256,256))]:
                    x = packed[kind]
                    assert x.dtype==np.dtype("<f2") and np.isfinite(x).all() and x.max()>x.min()
                    if name=="sam2":
                        assert x.shape==grid
                times.append(packed["seconds"].item())
                memory.append(packed["peak"].item())
        summary[scene] = [len(train),len(test)]
    print(json.dumps(dict(verified=len(times), views=summary,
                          mean_seconds=float(np.mean(times)), median_seconds=float(np.median(times)),
                          peak_mib=max(memory)),indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["sam2","sam3"])
    p.add_argument("image", type=Path, nargs="?")
    p.add_argument("--verify-cache", action="store_true")
    p.add_argument("--device", default=os.environ.get("GSN7_DEVICE","cpu"))
    a=p.parse_args()
    if a.verify_cache: verify_cache(a.name)
    elif a.image: run(a.name, a.image, a.device)
    else: p.error("pass a sample image or --verify-cache")
