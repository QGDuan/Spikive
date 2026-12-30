"""Frozen SAM 2.1 and SAM 3 image features with an FHGS-style prompt-free readout.

No network calls. Use GSN7_SAM_HOME for the source/cache root and
GSN7_SAM3_CHECKPOINT for a separately authorized local Meta SAM3 checkpoint.
"""
from pathlib import Path
import os
import sys

import numpy as np
import torch

HOME = Path(os.getenv("GSN7_SAM_HOME", Path.home() / ".cache/GaussianNeurons/sam"))


def _import_root(folder):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def _rgb(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("expected nonempty RGB uint8 [H,W,3]")
    return np.require(rgb, requirements=["C", "W"])


def _grids(decoder, coarse, skips):
    """Single-image embedding + both *already projected* SAM skip maps.

    The official predictor embeds a square resize without spatial padding.
    These are normalized image-coordinate grids, not padded SAM1 grids.
    The full interactive decoder would update coarse using a prompt and
    two-way attention first. We intentionally bypass that stage as in FHGS.
    """
    conv1, norm, act1, conv2, act2 = decoder.output_upscaling
    fine, medium = skips
    if (coarse.ndim != 4 or coarse.shape[:2] != (1, 256)
            or medium.shape != (1, 64, 2*coarse.shape[2], 2*coarse.shape[3])
            or fine.shape != (1, 32, 4*coarse.shape[2], 4*coarse.shape[3])):
        raise ValueError("unexpected SAM skip ordering or dimensions")
    mid = act1(norm(conv1(coarse) + medium))
    native = act2(conv2(mid) + fine)
    return {"encoder": coarse[0].float().contiguous(), "native": native[0].float().contiguous()}


class SAM2:
    def __init__(self, device, checkpoint=None):
        _import_root(HOME / "pkgs")
        _import_root(Path(os.getenv("GSN7_SAM2_SOURCE", HOME / "official")))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        size = os.environ.get("GSN7_SAM2_SIZE", "large")
        if size not in {"large", "tiny"}:
            raise ValueError("GSN7_SAM2_SIZE must be large or tiny")
        path = checkpoint or Path(os.getenv("GSN7_SAM2_CHECKPOINT", HOME / f"sam2.1_hiera_{size}.pt"))
        if not path.is_file():
            raise FileNotFoundError(path)
        self.checkpoint = str(path)
        cfg = f"configs/sam2.1/sam2.1_hiera_{size[0]}.yaml"
        model = build_sam2(cfg, str(path), device=str(device), mode="eval")
        self.model = model.eval().requires_grad_(False)
        self.predictor = SAM2ImagePredictor(self.model)

    @torch.inference_mode()
    def extract(self, rgb):
        p = self.predictor
        p.set_image(_rgb(rgb))
        try:
            return _grids(self.model.sam_mask_decoder, p.get_image_embedding(), p._features["high_res_feats"])
        finally:
            p.reset_predictor()


class SAM3:
    def __init__(self, device, checkpoint=None):
        path = checkpoint or Path(os.getenv("GSN7_SAM3_CHECKPOINT", ""))
        if not path.is_file():
            raise FileNotFoundError("Set GSN7_SAM3_CHECKPOINT to an authorized local Meta sam3.pt. "
                                    "This adapter does not download or request access.")
        self.checkpoint = str(path)
        _import_root(HOME / "pkgs")
        _import_root(Path(os.getenv("GSN7_SAM3_SOURCE", HOME / "official3")))
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        model = build_sam3_image_model(bpe_path=os.getenv("GSN7_SAM3_BPE"), device="cpu",
                                       load_from_HF=False, checkpoint_path=None,
                                       enable_inst_interactivity=True, eval_mode=True)
        # The official loader permits missing keys. Reject absent visual or
        # instance readout weights rather than returning untrained features.
        raw = torch.load(path, map_location="cpu", weights_only=True)
        weights = raw.get("model", raw)
        mapped = {}
        for key, val in weights.items():
            if key.startswith("detector."):
                mapped[key.removeprefix("detector.")] = val
            elif key.startswith("tracker."):
                mapped["inst_interactive_predictor.model." + key.removeprefix("tracker.")] = val
        roots = ("backbone.vision_backbone.", "inst_interactive_predictor.model.no_mem_embed",
                 "inst_interactive_predictor.model.sam_mask_decoder.output_upscaling.",
                 "inst_interactive_predictor.model.sam_mask_decoder.conv_s0.",
                 "inst_interactive_predictor.model.sam_mask_decoder.conv_s1.")
        keys = model.state_dict().keys()
        required = {k for k in keys if k.startswith(roots)}
        missing = sorted(required - mapped.keys())
        if missing or not all(any(k.startswith(r) for k in required) for r in roots):
            raise ValueError(f"checkpoint lacks SAM3 visual/interactive weights: {missing[:5]}")
        model.load_state_dict(mapped, strict=False)
        self.model = model.eval().requires_grad_(False).to(device)
        self.processor = Sam3Processor(self.model, device=str(device))

    @torch.inference_mode()
    def extract(self, rgb):
        from PIL import Image
        # PIL ensures the processor sees the correct original width/height.
        state = self.processor.set_image(Image.fromarray(_rgb(rgb)))
        out = state["backbone_out"]["sam2_backbone_out"]
        tracker = self.model.inst_interactive_predictor.model
        _, seq, _, sizes = tracker._prepare_backbone_features(out)
        seq[-1] = seq[-1] + tracker.no_mem_embed
        grids = [x.permute(1, 2, 0).reshape(1, -1, h, w) for x, (h, w) in zip(seq, sizes)]
        return _grids(tracker.sam_mask_decoder, grids[-1], grids[:-1])


def load(name, device="cuda", checkpoint=None):
    if name == "sam2":
        return SAM2(device, checkpoint)
    if name == "sam3":
        return SAM3(device, checkpoint)
    raise ValueError(f"unknown SAM family {name!r}")
