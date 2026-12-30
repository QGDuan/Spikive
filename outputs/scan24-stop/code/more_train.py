"""Fit FHGS geometry with fixed SAM features, in a new scene workspace."""

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dtu_scene import config


def make_trainer(c, out, end, prepared=False):
    sys.path[:0] = [str(c["project"]), str(c["project"] / "libs")]
    from core.backends import build_backend
    from core.scene import Scene
    from core.trainer import GaussianTrainer
    from utils import Config

    seed = c["gsn"]["random_seed"]
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    assert torch.cuda.is_available(), (
        "This path requires the GaussianNeurons CUDA environment"
    )
    cfg = Config()
    cfg._data["workspace"]["root"] = str(c["workspace"])
    cfg._data["dataset"]["input_path"] = str(c["input_path"])
    cfg._data["backend"]["type"] = "colmap_like" if prepared else "colmap"
    cfg._data["preprocess"]["overwrite"] = False
    cfg._data["output"]["save_visualization"] = False
    scene = Scene(cfg)
    scene.apply_update(build_backend(cfg).run())
    setup = cfg.gs_config()
    setup.update(
        model_path=str(out / "gs_model"),
        viewer={"enabled": False},
        lod=cfg.get("lod", {}),
    )
    setup["optimization"].update(
        iterations=end, snn_sh_weights_lr=0.0, snn_thresholds_lr=0.0
    )
    setup["training"]["camera_sampler"]["seed"] = seed
    setup["training"].update(save_iterations=[end], test_iterations=[])
    model = scene.gaussians
    print(
        "GPU",
        torch.cuda.get_device_name(),
        "cameras",
        scene.cameras.num_ready,
        "initial",
        model.num_points,
        "semantic",
        model.get_semantic.shape,
        "gradient",
        model.get_semantic.requires_grad,
    )
    return GaussianTrainer(scene, setup)


def training(r, end=1500):
    import json

    r = r.resolve()
    if (r / "scene" / f"gs_model/gs_{end}.ply").exists():
        return
    c = config(Path(__file__).with_name("dtu24.json"))
    c.update(
        workspace=r / "scene",
        input_path=r / "scene/images",
        model=f"gs_model/gs_{end}.ply",
    )
    assert (c["workspace"] / "cameras.bin").is_file() and (
        c["workspace"] / "images_undistorted"
    ).is_dir()
    (r / "config.json").write_text(json.dumps(c, default=str, indent=2) + "\n")
    start = time.perf_counter()
    t = make_trainer(c, c["workspace"], end)
    try:
        t.run()
        print("Time", round(time.perf_counter() - start, 3), flush=True)
    finally:
        t.cleanup()


if __name__ == "__main__":
    training(Path(sys.argv[1]))
