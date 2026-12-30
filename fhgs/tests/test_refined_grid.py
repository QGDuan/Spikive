"""The optional V8 readout is offline, frozen and independent of scene identity."""
from pathlib import Path

import numpy as np
import pytest
import torch

from core.feature import FeatureExtractor
from core.gsn_features import image_family
from core.gsn_features.refined import RefinedGrid, load_projection, readout


@pytest.mark.parametrize("teacher", ["sam1", "sam2", "dinov3", "radio"])
@pytest.mark.parametrize("size", [(3, 5), (4, 2)])
def test_refined_shape_and_frozen_norm(teacher, size):
    h, w = size
    image = np.zeros((h * 16, w * 16, 3), np.uint8)
    if teacher.startswith("sam"):
        features = dict(native=torch.randn(32, 4 * h, 4 * w), encoder=torch.randn(256, h, w))
    else:
        features = dict(native=torch.randn(384 if teacher == "dinov3" else 768, h, w))
    features["native"].requires_grad_()
    result = readout(teacher, features, image, load_projection(teacher))
    assert result.shape == (32, h * 4, w * 4)
    assert not result.requires_grad and result.is_contiguous()
    torch.testing.assert_close(result.norm(dim=0), torch.ones(4 * h, 4 * w))


def test_reject_wrong_projection(tmp_path):
    path = tmp_path / "wrong.npz"
    np.savez(path, teacher="sam1", W=np.eye(32, 288), mean=np.zeros(288))
    with pytest.raises(ValueError, match="another teacher"):
        load_projection("sam2", path)
    with pytest.raises(ValueError):
        load_projection("sam3")
    with pytest.raises(ValueError, match="image_scale"):
        RefinedGrid({"teacher": "radio", "image_scale": 2}).load_model("")


def test_feature_dispatch(monkeypatch):
    class Backend:
        def extract(self, rgb):
            return {"native": torch.eye(384, 6).reshape(384, 2, 3)}

    class Config(dict):
        semantic_dim = 32
        workspace = Path(".")

    monkeypatch.setattr(image_family, "load", lambda *args: Backend())
    c = Config({"features.module": "refined", "refined.teacher": "dinov3", "refined.device": "cpu"})
    dispatch = FeatureExtractor.from_config(c, "")
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="RGB"):
        dispatch.extractor.extract_single(image.astype(np.float32))
    f = dispatch.extractor.extract_single(image[:, ::-1])
    assert dispatch._crop_feature(f, image.shape[:2]) is f
    assert f.shape == dispatch.extractor.feature_shape == (32, 8, 12)
    dispatch.extractor.unload_model()
    with pytest.raises(RuntimeError):
        dispatch.extractor.extract_single(image)
