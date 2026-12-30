"""Validate masks and opacity using GaussianNeurons CUDA, without changing any project files."""

import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.special import expit

from pulse import Network


def from_ply(path, degree):
    from core.model import GaussianModel

    a = PlyData.read(str(path))["vertex"].data
    m = GaussianModel(3, 32, device=torch.device("cuda"))

    def fields(names):
        return torch.as_tensor(np.stack([a[x] for x in names], axis=1), device="cuda")

    def take(k, n):
        return fields(k + str(i) for i in range(n))

    def param(x):
        return torch.nn.Parameter(x.contiguous(), requires_grad=False)

    m._xyz = param(fields("xyz"))
    m._features_dc = param(take("f_dc_", 3)[:, None, :])
    m._features_rest = param(take("f_rest_", 45).reshape(-1, 3, 15).transpose(1, 2))
    m._semantic = take("semantic_", 32)
    m._scaling = param(take("scale_", 2))
    m._rotation = param(take("rot_", 4))
    m._opacity = param(fields(["opacity"]))
    m._snn_sh_weights = param(take("snn_sh_weight_", 16))
    m._snn_thresholds = param(fields(["snn_threshold"]))
    m.active_sh_degree = degree
    return m


def graph_controls(d, net):
    sc = np.load(d / "scene.npz")
    f = sc["f"]
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    s = np.repeat(np.arange(len(f)), np.diff(net.row))
    g = np.load(d / "graph.npz")

    def wire(dst, h):
        v = np.einsum("ij,ij->i", f[s], f[dst])
        w = (np.sqrt(h) * (expit(100 * (v - 0.85)) * 2 - 1)).astype("f4")
        return Network(net.row, dst, w, np.full_like(net.Bn, -0.08))

    direct = wire(net.dst, g["h"][np.lexsort((g["dst"], g["src"]))])
    xyz = sc["xyz"]
    nbr = cKDTree(xyz).query(xyz, k=13, workers=6)[1]
    other = nbr != np.arange(len(f))[:, None]
    valid = other & (other.cumsum(1) <= 12)
    close = nbr[valid].reshape(len(f), 12)
    rank = np.arange(len(s)) - net.row[s]
    h = g["h"][np.lexsort((-g["h"], g["src"]))]
    knn = wire(close[s, rank].astype("i4"), h)
    return direct, knn, f


def mkcam(wsp, view):
    from core.camera import Camera

    name, w, h, K, R, T = view
    return Camera(
        0,
        R.T,
        T,
        2 * np.arctan(w / 2 / K[0]),
        2 * np.arctan(h / 2 / K[1]),
        image_name=name,
        semantic=torch.zeros((32, h, w), dtype=torch.float32),
        width=w,
        height=h,
    )
