"""Use the local project's SAM and track assignment on six keyframes. No project writes."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

VIEWS = (35, 29, 25, 41, 14, 21)  # selected for track coverage, before reading images


def prepare(root, cache):
    root, cache = Path(root).resolve(), Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(root), str(root / "libs")]
    from core.feature import FeatureExtractor, SAMFeatureExtractorWrapper
    from core.feature_fusion import FeatureFusion
    from utils.image import load_image

    data = root / "fastlivo_doc/FAST-LIVO2/Log/GaussianNeurons/s10u_gs"
    torch.set_num_threads(min(10, torch.get_num_threads()))
    np.random.seed(42)
    ff = FeatureFusion(str(data), str(cache), str(cache / "unused.ply"))
    ff._load_data()
    for p in ff.points.values():
        keep = np.isin(p["image_ids"], VIEWS)
        for k in ("image_ids", "point2D_idxs"):
            p[k] = np.asarray(p[k])[keep]
    ff._assign_images()
    model = None
    for vid in VIEWS:
        view = ff.images[vid]
        cam = ff.cameras[view.camera_id]
        path = cache / f"sam-{vid}.pt"
        if not path.exists():
            if model is None:
                model = SAMFeatureExtractorWrapper({"device": "cpu", "upscale": True})
                model.load_model("libs/segment_anything/sam_vit_h_4b8939.pth")
            img = load_image(data / "images_undistorted" / view.name)
            assert img.shape[:2] == (cam.height, cam.width)
            start = time.perf_counter()
            with torch.inference_mode():
                _, feat = model.extract(img)
                torch.save(
                    FeatureExtractor(model, {})
                    ._crop_feature(feat, img.shape[:2])
                    .contiguous(),
                    path,
                )
            print("SAM", vid, round(time.perf_counter() - start, 2), "s", flush=True)
        feat = torch.load(path, map_location="cpu", weights_only=True)
        feat = FeatureExtractor(model, {})._upsample_to_size(
            feat, (cam.height, cam.width)
        )
        for p in ff.points.values():
            if p["assigned"] == vid:
                p["feature"] = ff._map_point_to_feature(p, view, vid, feat, cam).copy()
        del feat
    if model is not None:
        model.unload_model()
    valid = [(pid, p) for pid, p in ff.points.items() if p["feature"] is not None]
    print("Assigned", len(valid), "of", len(ff.points))
    path = cache / "scene.npz"
    np.savez(
        path,
        xyz=np.array([p["xyz"] for _, p in valid]),
        f=np.array([p["feature"] for _, p in valid]),
        pid=[pid for pid, p in valid],
        q=np.array([p["livo"]["rotation"] for _, p in valid]),
        scale=np.array([p["livo"]["scale"] for _, p in valid]),
        assigned=[p["assigned"] for _, p in valid],
        R=np.stack([ff.images[v].qvec2rotmat() for v in VIEWS]),
        t=np.stack([ff.images[v].tvec for v in VIEWS]),
        intr=cam.params,
        wh=(cam.width, cam.height),
    )
    return path


if __name__ == "__main__":
    prepare(sys.argv[1], sys.argv[2])
