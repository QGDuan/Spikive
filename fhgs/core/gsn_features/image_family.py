"""Frozen patch features for RGB uint8 frames. No network calls or implicit weights.

GSN7_IMAGE_ROOT points to an audited offline package tree. Both encoders retain
the full field of view. image_scale=2 doubles the sampling resolution up to 2048 pixels.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

DEFAULT = Path.home() / ".cache/GaussianNeurons/image_family"
DINO = "vit_small_patch16_dinov3.lvd1689m"
RADIO = "C-RADIOv3-B"
FILES = {
    "dinov3": (
        DINO,
        "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040",
    ),
    "radio": (
        RADIO,
        "27881c65f10ab2a16d4b2bda2d6f52ddc8410b0980837fc96914e72a7d190b9b",
    ),
}


def _file(path: Path, expected: str) -> Path:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch at {path}")
    return path


def _dinov3(weights: Path):
    import timm

    model = timm.create_model(
        DINO, pretrained=False, num_classes=0, dynamic_img_size=True
    )
    model.load_state_dict(load_file(weights), strict=True)
    if model.num_prefix_tokens != 5 or tuple(model.patch_embed.patch_size) != (16, 16):
        raise ValueError("DINOv3 token layout changed")
    return model


def _radio(root: Path, weights: Path):
    # Use the published NVIDIA PyTorch implementation. No remote-code loader
    # or automatic pretrained downloads. The HF checkpoint has a single extra
    # "radio_model." namespace around the native RADIOModel.
    cfg = json.loads(
        _file(
            root / RADIO / "config.json",
            "f78c3717c6ba4059521ec4a5f70dfbc7c8b436f34202e893e9a7b55869ed9c5b",
        ).read_text()
    )
    if cfg["version"] != "c-radio_v3-b" or cfg["args"]["pretrained"]:
        raise ValueError("Expected C-RADIOv3-B from an offline state dict")
    repo = (root / "RADIO-main").resolve()
    # NVlabs/RADIO 4ffaf15d0ff48197c194e306772bdb5fb92db230. Validate
    # the complete Python package prior to importing any of its submodules.
    code_hash = hashlib.sha256()
    for file in sorted((repo / "radio").rglob("*.py")):
        code_hash.update(
            file.relative_to(repo).as_posix().encode()
            + b"\0"
            + file.read_bytes()
            + b"\0"
        )
    if (
        code_hash.hexdigest()
        != "25649cc898c2b361a0684e77df4783a9a798c09123e8391adb93433ea0486228"
    ):
        raise RuntimeError("Install the pinned NVlabs/RADIO revision under RADIO-main")
    sys.path.insert(0, str(repo))
    try:
        from radio.input_conditioner import get_default_conditioner
        from radio.radio_model import RADIOModel, create_model_from_args

        if not Path(sys.modules["radio"].__file__).resolve().is_relative_to(repo):
            raise ImportError("Another radio package is already loaded")
    finally:
        sys.path.remove(str(repo))
    args = namedtuple("RADIOArgs", cfg["args"])(**cfg["args"])
    backbone = create_model_from_args(args)
    conditioner = get_default_conditioner()
    conditioner.dtype = torch.float32
    summaries = torch.tensor(
        [i for i, t in enumerate(args.teachers) if t.get("use_summary", True)]
    )
    model = RADIOModel(
        backbone,
        conditioner,
        summary_idxs=summaries,
        patch_size=cfg["patch_size"],
        max_resolution=cfg["max_resolution"],
        window_size=cfg["vitdet_window_size"],
        preferred_resolution=cfg["preferred_resolution"],
        adaptors={},
    )
    state = load_file(weights)
    if not all(k.startswith("radio_model.") for k in state):
        raise ValueError("Unknown RADIO weight namespace")
    model.load_state_dict(
        {k.removeprefix("radio_model."): v for k, v in state.items()}, strict=True
    )
    return model


def patch_grid(height, width, scale):
    """Preserve the field of view even for high-resolution RGB cameras."""
    if min(height, width) < 1 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid RGB dimensions or image_scale")
    scale = min(scale, 2048.0 / max(height, width))
    return tuple(max(1, int(np.floor(v * scale / 16 + 0.5))) for v in (height, width))


class FrozenPatches:
    def __init__(self, name, model, device):
        self.image_scale = 1.0
        self.name = name
        self.device = torch.device(device)
        self.model = model.requires_grad_(False).eval().to(self.device)
        self.channels = 384 if name == "dinov3" else 768

    @torch.no_grad()
    def extract(self, rgb: np.ndarray) -> dict[str, torch.Tensor]:
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[-1] != 3
            or min(rgb.shape) < 1
        ):
            raise ValueError("Expected a non-empty HWC, uint8 RGB ndarray")
        ph, pw = patch_grid(*rgb.shape[:2], float(self.image_scale))
        # Positive contiguous strides even for OpenCV BGR[..., ::-1].
        x = torch.from_numpy(np.array(rgb, order="C", copy=True)).to(
            self.device, torch.float32
        )
        x = x.permute(2, 0, 1)[None].div_(255)
        x = (
            F.interpolate(
                x,
                size=(ph * 16, pw * 16),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            .clamp_(0, 1)
            .contiguous()
        )
        if self.name == "dinov3":
            x.sub_(x.new_tensor([0.485, 0.456, 0.406])[:, None, None])
            x.div_(x.new_tensor([0.229, 0.224, 0.225])[:, None, None])
            tokens = self.model.forward_features(x)[:, self.model.num_prefix_tokens :]
        else:
            # The pretrained RGB conditioner is part of the original state.
            _, tokens = self.model(x)
        if tokens.shape != (1, ph * pw, self.channels):
            raise ValueError(
                f"Unexpected {self.name} spatial token shape {tuple(tokens.shape)}"
            )
        out = tokens[0].T.reshape(self.channels, ph, pw).float().contiguous()
        if not torch.isfinite(out).all():
            raise FloatingPointError(f"{self.name} returned non-finite features")
        return {"native": out}


def load(name, device="cuda", checkpoint=None):
    if name not in FILES:
        raise ValueError(f"Expected one of {list(FILES)}, got {name!r}")
    root = Path(os.environ.get("GSN7_IMAGE_ROOT", DEFAULT))
    folder, sha256 = FILES[name]
    path = _file(checkpoint or root / folder / "model.safetensors", sha256)
    return FrozenPatches(
        name, _dinov3(path) if name == "dinov3" else _radio(root, path), device
    )
