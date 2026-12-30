"""Tests for the optional backbones. No network or pretrained data required."""

import numpy as np
import pytest
import torch

from core.feature import FeatureExtractor
from core import gsn_features as fg


def test_valid_grid_retains_landscape_and_portrait():
    model = fg.DINOv3Grid({"device": "cpu"})
    dispatch = FeatureExtractor(model, {})
    data = torch.arange(32 * 4 * 8).reshape(32, 4, 8)
    for size in [(400, 800), (800, 400)]:
        assert dispatch._crop_feature(data, size) is data


def test_original_sam_crop_is_unchanged():
    dispatch = FeatureExtractor(object(), {})
    data = torch.ones(32, 256, 256)
    assert dispatch._crop_feature(data, (4, 8)).shape == (32, 128, 256)
    assert dispatch._crop_feature(data, (8, 4)).shape == (32, 256, 128)


@pytest.mark.parametrize("name,channels", [("dinov3", 384), ("radio", 768)])
@pytest.mark.parametrize("scale", [1, 2])
def test_frozen_projection(monkeypatch, name, channels, scale):
    from core.gsn_features import image_family

    class MockEncoder:
        def extract(self, _rgb):
            return {"native": torch.eye(self.channels, 6).reshape(self.channels, 2, 3)}
    mock = MockEncoder()
    mock.channels = channels
    monkeypatch.setattr(image_family, "load", lambda *a: mock)
    cls = fg.DINOv3Grid if name == "dinov3" else fg.RadioGrid
    grid = cls({"device": "cpu", "image_scale": scale})
    grid.load_model("")
    feature, extra = grid.extract(np.zeros((31, 46, 3), np.uint8))
    torch.testing.assert_close(feature.flatten(1), grid.projection[:, :6])
    assert mock.image_scale == scale and not feature.requires_grad and extra is None
    assert grid.feature_shape == (32, 2, 3)


def test_sam3_requires_local_checkpoint(monkeypatch, tmp_path):
    monkeypatch.delenv("GSN7_SAM3_CHECKPOINT", raising=False)
    with pytest.raises(FileNotFoundError, match="GSN7_SAM3_CHECKPOINT"):
        fg.SAM3Grid({"device": "cpu"}).load_model(str(tmp_path / "absent.pt"))


def test_refuse_incompatible_rasterizer_width():
    class Config:
        semantic_dim = 768
        def get(self, key, default=None):
            return "radio" if key == "features.module" else default
    with pytest.raises(ValueError, match="semantic_dim=32"):
        FeatureExtractor.from_config(Config(), "")


@pytest.mark.parametrize("height,width,scale,grid", [
    (487, 877, 1, (30, 55)), (487, 877, 2, (61, 110)),
    (2160, 3840, 1, (72, 128)), (3840, 2160, 2, (128, 72)),
])
def test_patch_grid(height, width, scale, grid):
    from core.gsn_features.image_family import patch_grid

    assert patch_grid(height, width, scale) == grid
