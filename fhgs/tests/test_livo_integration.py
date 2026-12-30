from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.backends import build_backend
from core.backends.colmap import ColmapBackend, ColmapLikeBackend, LivoBackend, is_livo_workspace
from core.feature_fusion import FeatureFusion
from core.model import GaussianModel
from pointcloud.ply import fetchPly
from utils.math import BasicPointCloud


class _Config(SimpleNamespace):
    colmap_enabled = True

    def get(self, key, default=None):
        return getattr(self, key.replace(".", "_"), default)


def _make_livo_marker_workspace(root: Path) -> None:
    (root / "images_undistorted").mkdir(parents=True)
    (root / "images_undistorted" / "00001.png").write_bytes(b"x")
    for name in ("cameras.bin", "images.bin", "points3D.bin", "points3d_livo_init.ply"):
        (root / name).write_bytes(b"x")
    (root / "livo_gaussian_init_meta.json").write_text(
        json.dumps({"format": "fast_livo2_gaussian_neurons_init_v1"}),
        encoding="utf-8",
    )


def test_livo_workspace_detection_and_auto_backend_selection(tmp_path):
    _make_livo_marker_workspace(tmp_path)
    cfg = _Config(workspace=tmp_path, input_path=tmp_path, backend_type="colmap")

    assert is_livo_workspace(tmp_path)
    assert isinstance(build_backend(cfg), LivoBackend)


def test_explicit_non_colmap_backend_is_not_overridden_by_livo_detection(tmp_path):
    _make_livo_marker_workspace(tmp_path)
    cfg = _Config(workspace=tmp_path, input_path=tmp_path, backend_type="colmap_like")

    assert isinstance(build_backend(cfg), ColmapLikeBackend)


def test_plain_colmap_workspace_still_selects_colmap_backend(tmp_path):
    cfg = _Config(workspace=tmp_path, input_path=tmp_path, backend_type="colmap")

    assert not is_livo_workspace(tmp_path)
    assert isinstance(build_backend(cfg), ColmapBackend)


def test_livo_ply_priors_initialize_scale_and_rotation(tmp_path):
    ply_path = tmp_path / "livo.ply"
    with ply_path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write("element vertex 2\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("property float scale_0\nproperty float scale_1\nproperty float scale_2\n")
        f.write("property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n")
        for r in range(3):
            for c in range(3):
                f.write(f"property float cov_{r}{c}\n")
        f.write("property float normal_confidence\n")
        f.write("property float geometry_confidence\n")
        f.write("property float track_confidence\n")
        f.write("property uint source_flags\n")
        for idx in range(32):
            f.write(f"property float semantic_{idx}\n")
        f.write("end_header\n")
        rows = [
            [0, 0, 0, 0, 0, 1, 255, 0, 0, 0.2, 0.3, 0.04, 1, 0, 0, 0, *([0.0] * 9), 0.1, 0.2, 0.9, 17],
            [1, 0, 0, 0, 1, 0, 0, 255, 0, 0.4, 0.5, 0.06, 0, 1, 0, 0, *([0.0] * 9), 0.3, 0.4, 0.8, 13],
        ]
        for row in rows:
            row.extend([0.0] * 32)
            f.write(" ".join(str(v) for v in row) + "\n")

    pcd = fetchPly(str(ply_path), semantic_dim=32, use_livo_priors=True)
    model = GaussianModel(sh_degree=0, semantic_dim=32, device=torch.device("cpu"))
    model.init_from_pointcloud(pcd)

    assert torch.allclose(model.get_scaling, torch.tensor([[0.2, 0.3], [0.4, 0.5]], dtype=torch.float32), atol=1e-6)
    assert torch.allclose(model.get_rotation, torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.float32), atol=1e-6)
    assert model.livo_scale_2.shape == (2, 1)
    assert model.livo_confidences.shape == (2, 3)
    assert torch.equal(model.livo_source_flags.cpu(), torch.tensor([17, 13]))


def test_plain_pointcloud_init_without_livo_priors_keeps_default_shapes():
    pcd = BasicPointCloud(
        points=np.zeros((2, 3), dtype=np.float32),
        colors=np.ones((2, 3), dtype=np.float32),
        normals=np.zeros((2, 3), dtype=np.float32),
        semantics=np.zeros((2, 32), dtype=np.float32),
    )
    model = GaussianModel(sh_degree=0, semantic_dim=32, device=torch.device("cpu"))
    model.init_from_pointcloud(pcd)

    assert model._scaling.shape == (2, 2)
    assert model._rotation.shape == (2, 4)
    assert model.livo_source_flags is None


def test_feature_fusion_writes_livo_priors_to_fused_ply(tmp_path):
    output = tmp_path / "points3d_with_features.ply"
    fusion = FeatureFusion(colmap_dir=str(tmp_path), feature_dir=str(tmp_path / "semantics"), output_path=str(output))
    fusion.semantic_dim = 2
    fusion.livo_priors = {1: {}}
    fusion.points = {
        1: {
            "feature": np.array([0.5, 0.25], dtype=np.float32),
            "xyz": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "rgb": np.array([10, 20, 30], dtype=np.uint8),
            "livo": {
                "normal": np.array([0.0, 0.0, 1.0], dtype=np.float32),
                "scale": np.array([0.2, 0.3], dtype=np.float32),
                "scale_2": 0.04,
                "rotation": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "covariance": np.eye(3, dtype=np.float32) * 0.01,
                "confidence": np.array([0.1, 0.2, 0.9], dtype=np.float32),
                "source_flags": 17,
            },
        }
    }

    fusion._save_raw_ply([fusion.points[1]])
    pcd = fetchPly(str(output), semantic_dim=2, use_livo_priors=True)

    assert np.allclose(pcd.livo_scales, np.array([[0.2, 0.3]], dtype=np.float32))
    assert np.allclose(pcd.livo_rotations, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    assert np.allclose(pcd.livo_confidences, np.array([[0.1, 0.2, 0.9]], dtype=np.float32))
    assert pcd.livo_source_flags.tolist() == [17]
