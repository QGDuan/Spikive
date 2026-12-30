"""RGB-only frozen grids. All valid cells cover the input image, including edges."""
from pathlib import Path

import numpy as np
import torch

from ..feature import BaseFeatureExtractor, register_extractor
from utils import deep_cleanup

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def absolute(path):
    if not path:
        return None
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT / path


class FrozenGrid(BaseFeatureExtractor):
    valid_grid = True
    backend = ""

    def load_model(self, checkpoint_path):
        self._shape = None
        self.projection = None
        self.encoder = None
        ckpt = absolute(checkpoint_path)
        if self.backend in ("sam2", "sam3"):
            from .sam_family import load
            self.encoder = load(self.backend, self.device, ckpt)
            return

        from .image_family import load
        self.encoder = load(self.backend, self.device, ckpt)
        scale = float(self.config.get("image_scale", 1.0))
        if scale not in (1.0, 2.0):
            raise ValueError("image_scale must be 1 or 2")
        self.encoder.image_scale = scale
        name = self.backend + ("hi" if scale == 2.0 else "")
        path = absolute(self.config.get("projection")) or HERE / (name + ".dat")
        matrix = np.fromfile(path, "<f4").reshape(32, self.encoder.channels)
        if not np.allclose(matrix @ matrix.T, np.eye(32), atol=1e-5):
            raise ValueError(f"Expected 32 orthonormal rows in {path}")
        self.projection = torch.from_numpy(matrix).to(self.device)

    @torch.inference_mode()
    def extract(self, image):
        if self.encoder is None:
            raise RuntimeError("Load a frozen encoder before extraction")
        dense = self.encoder.extract(image)["native"].float()
        if self.projection is not None:
            dense = torch.einsum("dc,chw->dhw", self.projection, dense)
        if dense.ndim != 3 or dense.size(0) != 32 or not torch.isfinite(dense).all():
            raise ValueError("Invalid FHGS feature map")
        self._shape = tuple(dense.shape)
        return dense.contiguous(), None

    @property
    def feature_shape(self):
        if self._shape is None:
            raise RuntimeError("Grid size depends on the RGB input. Extract a frame first.")
        return self._shape

    @property
    def upscaled_shape(self):
        return None

    def unload_model(self):
        self.encoder = self.projection = None
        deep_cleanup()


@register_extractor("sam2")
class SAM2Grid(FrozenGrid):
    backend = "sam2"


@register_extractor("sam3")
class SAM3Grid(FrozenGrid):
    backend = "sam3"


@register_extractor("dinov3")
class DINOv3Grid(FrozenGrid):
    backend = "dinov3"


@register_extractor("radio")
class RadioGrid(FrozenGrid):
    backend = "radio"
