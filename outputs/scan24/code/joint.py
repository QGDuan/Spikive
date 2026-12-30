"""Run a side branch in the project's real trainer, after densification/Adam and before save."""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dtu_scene import config


def make_trainer(c, out, end):
    sys.path.insert(0, str(c["project"]))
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
    cfg._data["backend"]["type"] = "colmap_like"
    scene = Scene(cfg)
    if c["joint"].get("stable_ids", False):
        from identity import TrackedGaussians

        scene.gaussians = TrackedGaussians(
            sh_degree=cfg.get("gs.model.sh_degree", 3),
            semantic_dim=cfg.semantic_dim,
            device=scene.device,
        )
        scene.updater.gaussians = scene.gaussians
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


def main():
    a = argparse.ArgumentParser()
    a.add_argument("config")
    a.add_argument("out", type=Path)
    a.add_argument("--end", type=int)
    a.add_argument("--fhgs-only", action="store_true")
    args = a.parse_args()
    c = config(args.config)
    end = args.end or c["joint"]["iterations"]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    t = make_trainer(c, out, end)
    try:
        if not args.fhgs_only:
            from observer import attach

            attach(t, c, out, end)
        t.run()
        print(
            "Complete",
            end,
            "time",
            round(time.perf_counter() - start, 3),
            "peak allocated MB",
            torch.cuda.max_memory_allocated() / 1e6,
        )
    finally:
        t.cleanup()


if __name__ == "__main__":
    main()
