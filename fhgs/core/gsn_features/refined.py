"""Frozen FHGS readout with fitted, centered projection and valid-image coordinates."""

import sys
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from . import HERE, PROJECT, FrozenGrid, absolute, register_extractor

WIDTH = {"sam1": 288, "sam2": 288, "dinov3": 384, "radio": 768}


def load_projection(teacher, path=None):
    if teacher not in WIDTH:
        raise ValueError(f"Expected one of {tuple(WIDTH)}, got {teacher!r}")
    with np.load(path or HERE / "projections" / f"{teacher}.npz", allow_pickle=False) as data:
        if str(data["teacher"].item()) != teacher:
            raise ValueError("Projection belongs to another teacher")
        matrix, mean = data["W"], data["mean"]
    width = WIDTH[teacher]
    if (matrix.shape != (32, width) or mean.shape != (width,)
            or not np.isfinite(matrix).all() or not np.isfinite(mean).all()):
        raise ValueError("Invalid FHGS projection parameters")
    return torch.from_numpy(matrix).float(), torch.from_numpy(mean).float()


def _resize(x, size, mode="bilinear"):
    align = {} if mode == "area" else {"align_corners": False}
    return F.interpolate(x[None], size=size, mode=mode, **align)[0]


def _guided(tokens, rgb):
    """Bilinear patch interpolation, weighted by local color agreement on the RGB grid."""
    h, w = tokens.shape[1:]
    size = (4 * h, 4 * w)
    coarse = _resize(rgb, (h, w), "area")
    fine = _resize(rgb, size, "area")
    noise = (fine - _resize(coarse, size)).square().sum(0).mean().clamp_min(1 / 255**2)
    y, x = [(torch.arange(dim) + 0.5) * 0.25 - 0.5 for dim in size]
    row, col = y.floor().long(), x.floor().long()
    result, norm = 0, 0
    for dy in (0, 1):
        for dx in (0, 1):
            iy, ix = (row + dy).clamp(0, h - 1), (col + dx).clamp(0, w - 1)
            prior = (1 - (row + dy - y).abs())[:, None] * (1 - (col + dx - x).abs())
            distance = (fine - coarse[:, iy[:, None], ix]).square().sum(0)
            weight = prior * noise / (noise + distance)
            result = result + tokens[:, iy[:, None], ix] * weight
            norm = norm + weight
    return result / norm.clamp_min(1e-15)


@torch.inference_mode()
def readout(teacher, grids, image, projection):
    """Use the experiment's half-precision grid transport and FP32 CPU projection."""
    matrix, mean = projection

    def project(key, channels):
        raw = grids[key].detach().to(device="cpu", dtype=torch.float32)
        if raw.ndim != 3 or raw.shape[0] != matrix[:, channels].shape[1]:
            raise ValueError(f"Invalid {teacher} {key} channel count")
        x = F.normalize(raw.half().float(), dim=0)
        values = matrix[:, channels] @ (x.flatten(1) - mean[channels, None])
        return values.reshape(32, *x.shape[1:])

    if teacher in ("sam1", "sam2"):
        fine = project("native", slice(32))
        dense = fine + _resize(project("encoder", slice(32, None)), fine.shape[1:])
    else:
        rgb = torch.from_numpy(np.array(image, copy=True, order="C")).float().permute(2, 0, 1)
        dense = _guided(project("native", slice(None)), rgb / 255)
    if not torch.isfinite(dense).all():
        raise ValueError("Non-finite FHGS grid")
    return F.normalize(dense, dim=0).contiguous()


def _global_heads(attn, x):
    """Split independent attention heads, keeping the full spatial key set."""
    from segment_anything.modeling.image_encoder import add_decomposed_rel_pos

    batch, height, width, _ = x.shape
    length = height * width
    qkv = attn.qkv(x).reshape(batch, length, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    chunks = []
    for part in qkv.reshape(3, batch * attn.num_heads, length, -1).split(2, dim=1):
        q, k, v = part.unbind(0)
        scores = (q * attn.scale) @ k.transpose(-2, -1)
        if attn.use_rel_pos:
            size = (height, width)
            scores = add_decomposed_rel_pos(scores, q, attn.rel_pos_h, attn.rel_pos_w, size, size)
        chunks.append(scores.softmax(-1) @ v)
        del scores
    joined = torch.cat(chunks, 0).view(batch, attn.num_heads, height, width, -1)
    return attn.proj(joined.permute(0, 2, 3, 1, 4).reshape(batch, height, width, -1))


class _SAM1:
    def __init__(self, checkpoint, device):
        if str(PROJECT / "libs") not in sys.path:
            sys.path.insert(0, str(PROJECT / "libs"))
        from segment_anything import SamFeatureExtractor, sam_model_registry

        path = checkpoint or PROJECT / "libs/segment_anything/sam_vit_h_4b8939.pth"
        sam = sam_model_registry["vit_h"](checkpoint=str(path)).to(device).eval().requires_grad_(False)
        for block in sam.image_encoder.blocks:
            if block.window_size == 0:
                block.attn.forward = MethodType(_global_heads, block.attn)
        self.engine = SamFeatureExtractor(sam)
        self.engine.upscale.eval().requires_grad_(False)

    def extract(self, image):
        self.engine.set_image(image, image_format="RGB")
        h, w = image.shape[:2]

        def crop(z):
            rows, cols = z.shape[-2:]
            return z[0, :, :max(1, rows * h // max(h, w)), :max(1, cols * w // max(h, w))].contiguous()

        return {"encoder": crop(self.engine.get_features()), "native": crop(self.engine.get_upscaled_features())}


@register_extractor("refined")
class RefinedGrid(FrozenGrid):
    """Optional teacher-specific readout for the existing 32-channel FHGS CUDA path."""

    def load_model(self, checkpoint_path):
        self._shape = self.encoder = None
        self.backend = self.config.get("teacher", "sam1")
        if float(self.config.get("image_scale", 1.0)) != 1.0:
            raise ValueError("The refined projections use image_scale=1")
        self.projection = load_projection(self.backend, absolute(self.config.get("projection")))
        checkpoint = absolute(checkpoint_path)
        if self.backend == "sam1":
            self.encoder = _SAM1(checkpoint, self.device)
        elif self.backend == "sam2":
            from .sam_family import load
            self.encoder = load(self.backend, self.device, checkpoint)
        else:
            from .image_family import load
            self.encoder = load(self.backend, self.device, checkpoint)

    @torch.inference_mode()
    def extract(self, image):
        if self.encoder is None:
            raise RuntimeError("Load the model first")
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1):
            raise ValueError("Expected nonempty RGB uint8 [H,W,3]")
        image = np.ascontiguousarray(image)
        features = readout(self.backend, self.encoder.extract(image), image, self.projection)
        self._shape = tuple(features.shape)
        return features.to(self.device), None
