from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import re

import numpy as np
import torch
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.model import GaussianModel, SNN_SH_WEIGHT_DIM
from pointcloud.ply import fetchPly
from utils.math import BasicPointCloud


def _add_two_points(model: GaussianModel) -> GaussianModel:
    xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    semantics = torch.zeros((2, model.semantic_dim), dtype=torch.float32)
    model.add_points(xyz, colors, semantics=semantics)
    return model


def _write_legacy_ply(path: Path, count: int = 2) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {count}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        for idx in range(32):
            f.write(f"property float semantic_{idx}\n")
        f.write("end_header\n")
        for _ in range(count):
            f.write("0 0 0 0 0 0 255 255 255 " + " ".join(["0"] * 32) + "\n")


def test_snn_placeholders_empty_and_added_shapes():
    model = GaussianModel(sh_degree=0, semantic_dim=32, device=torch.device("cpu"))

    assert model.get_snn_sh_weights.shape == (0, SNN_SH_WEIGHT_DIM)
    assert model.get_snn_thresholds.shape == (0, 1)

    _add_two_points(model)

    assert model.get_snn_sh_weights.shape == (2, SNN_SH_WEIGHT_DIM)
    assert model.get_snn_thresholds.shape == (2, 1)
    assert torch.allclose(model.get_snn_sh_weights, torch.zeros_like(model.get_snn_sh_weights))
    assert torch.allclose(model.get_snn_thresholds, torch.zeros_like(model.get_snn_thresholds))


def test_snn_optimizer_groups_default_to_zero_lr_and_follow_prune():
    model = _add_two_points(GaussianModel(sh_degree=0, semantic_dim=32, device=torch.device("cpu")))
    model.setup_optimizer({}, spatial_lr_scale=1.0)

    groups = {group["name"]: group for group in model.optimizer.param_groups}
    assert groups["snn_sh_weights"]["lr"] == 0.0
    assert groups["snn_thresholds"]["lr"] == 0.0

    model.prune_points(torch.tensor([True, False]))

    assert model.get_snn_sh_weights.shape == (1, SNN_SH_WEIGHT_DIM)
    assert model.get_snn_thresholds.shape == (1, 1)
    assert groups["snn_sh_weights"]["params"][0].shape == (1, SNN_SH_WEIGHT_DIM)
    assert groups["snn_thresholds"]["params"][0].shape == (1, 1)


def test_snn_densification_clone_copies_placeholders():
    model = _add_two_points(GaussianModel(sh_degree=0, semantic_dim=32, device=torch.device("cpu")))
    model._snn_sh_weights.data[0, 0] = 3.0
    model._snn_thresholds.data[0, 0] = 0.25
    model.percent_dense = 1.0

    grads = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    model.densify_and_clone(grads, grad_threshold=0.5, scene_extent=10.0)

    assert model.get_snn_sh_weights.shape == (3, SNN_SH_WEIGHT_DIM)
    assert model.get_snn_thresholds.shape == (3, 1)
    assert model.get_snn_sh_weights[-1, 0].item() == 3.0
    assert model.get_snn_thresholds[-1, 0].item() == 0.25


def test_legacy_ply_loads_with_default_snn_placeholders(tmp_path):
    ply_path = tmp_path / "legacy.ply"
    _write_legacy_ply(ply_path, count=2)

    pcd = fetchPly(str(ply_path), semantic_dim=32)
    model = GaussianModel.from_pointcloud(pcd, sh_degree=0)

    assert model.get_snn_sh_weights.shape == (2, SNN_SH_WEIGHT_DIM)
    assert model.get_snn_thresholds.shape == (2, 1)
    assert torch.allclose(model.get_snn_sh_weights, torch.zeros_like(model.get_snn_sh_weights))
    assert torch.allclose(model.get_snn_thresholds, torch.zeros_like(model.get_snn_thresholds))


def test_saved_gaussian_ply_contains_snn_fields(tmp_path):
    weights = np.arange(2 * SNN_SH_WEIGHT_DIM, dtype=np.float32).reshape(2, SNN_SH_WEIGHT_DIM)
    thresholds = np.array([[0.1], [0.2]], dtype=np.float32)
    pcd = BasicPointCloud(
        points=np.zeros((2, 3), dtype=np.float32),
        colors=np.ones((2, 3), dtype=np.float32),
        normals=np.zeros((2, 3), dtype=np.float32),
        semantics=np.zeros((2, 32), dtype=np.float32),
        snn_sh_weights=weights,
        snn_thresholds=thresholds,
    )
    model = GaussianModel.from_pointcloud(pcd, sh_degree=0)
    ply_path = tmp_path / "with_snn.ply"

    model.save_ply(str(ply_path))
    vertices = PlyData.read(str(ply_path))["vertex"]
    property_names = {p.name for p in vertices.properties}

    assert "snn_sh_weight_15" in property_names
    assert "snn_threshold" in property_names
    assert np.allclose(np.vstack([vertices[f"snn_sh_weight_{i}"] for i in range(SNN_SH_WEIGHT_DIM)]).T, weights)
    assert np.allclose(np.asarray(vertices["snn_threshold"])[:, None], thresholds)


def test_pointcloud_ply_loads_snn_fields(tmp_path):
    ply_path = tmp_path / "pointcloud_snn.ply"
    weights = np.arange(2 * SNN_SH_WEIGHT_DIM, dtype=np.float32).reshape(2, SNN_SH_WEIGHT_DIM)
    thresholds = np.array([0.1, 0.2], dtype=np.float32)
    with ply_path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write("element vertex 2\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        for idx in range(32):
            f.write(f"property float semantic_{idx}\n")
        for idx in range(SNN_SH_WEIGHT_DIM):
            f.write(f"property float snn_sh_weight_{idx}\n")
        f.write("property float snn_threshold\n")
        f.write("end_header\n")
        for row in range(2):
            values = ["0", "0", "0", "0", "0", "0", "255", "255", "255"]
            values.extend(["0"] * 32)
            values.extend(str(v) for v in weights[row])
            values.append(str(thresholds[row]))
            f.write(" ".join(values) + "\n")

    pcd = fetchPly(str(ply_path), semantic_dim=32)

    assert np.allclose(pcd.snn_sh_weights, weights)
    assert np.allclose(pcd.snn_thresholds, thresholds[:, None])


def test_snn_cuda_dataflow_uses_decoded_activation_weight_in_render():
    root = Path(__file__).resolve().parents[1]
    forward_cu = root / "libs" / "non_diff_mechanism" / "cuda_rasterizer" / "forward.cu"
    backward_cu = root / "libs" / "non_diff_mechanism" / "cuda_rasterizer" / "backward.cu"

    forward_src = forward_cu.read_text(encoding="utf-8")
    backward_src = backward_cu.read_text(encoding="utf-8")

    assert "computeSnnWeightFromSH" in forward_src
    assert "computeSnnWeightFromSH" in backward_src
    assert "snn_activation_weights[idx] = computeSnnWeightFromSH" in forward_src
    assert re.search(r"renderCUDA\([^)]*snn_activation_weights", forward_src, re.S)
    assert re.search(r"renderCUDA\([^)]*snn_activation_weights", backward_src, re.S)
    assert not re.search(r"renderCUDA\([^)]*snn_sh_weights", forward_src, re.S)
    assert not re.search(r"renderCUDA\([^)]*snn_sh_weights", backward_src, re.S)


def run_without_pytest():
    test_snn_placeholders_empty_and_added_shapes()
    test_snn_optimizer_groups_default_to_zero_lr_and_follow_prune()
    test_snn_densification_clone_copies_placeholders()
    with TemporaryDirectory() as root:
        test_legacy_ply_loads_with_default_snn_placeholders(Path(root))
    with TemporaryDirectory() as root:
        test_saved_gaussian_ply_contains_snn_fields(Path(root))
    with TemporaryDirectory() as root:
        test_pointcloud_ply_loads_snn_fields(Path(root))
    test_snn_cuda_dataflow_uses_decoded_activation_weight_in_render()


if __name__ == "__main__":
    run_without_pytest()
