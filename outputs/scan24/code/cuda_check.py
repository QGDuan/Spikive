"""Validate masks and opacity using GaussianNeurons CUDA, without changing any project files."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.special import expit

from dtu_scene import build, config, inputs
from dtu_scene import render as project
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
    feat = torch.load(
        wsp / "semantics" / Path(name).with_suffix(".pt"),
        weights_only=True,
        map_location="cpu",
    )
    if feat.shape != (32, h, w):
        raise ValueError((name, feat.shape, w, h))
    return Camera(
        0,
        R.T,
        T,
        2 * np.arctan(w / 2 / K[0]),
        2 * np.arctan(h / 2 / K[1]),
        image_name=name,
        semantic=feat,
        width=w,
        height=h,
    )


def get_mask(net, seed, k, f):
    if net is None:
        return np.flatnonzero(f @ f[seed] >= 0.85)
    waves, _ = net.click(seed, k)
    return sum(waves, [])


@torch.no_grad()
def run(c, d, j):
    scene, f, views = inputs(c)
    from core.renderer import render

    cv2.setNumThreads(1)
    task = json.loads(Path(__file__).with_name("targets.json").read_text())
    cams = [mkcam(c["workspace"], v) for v in views if v[0] in task["views"]]
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)

    def draw(cam, m, color=None):
        return render(cam, m, pipe, bg, override_color=color)

    gsn = Network.load(d / "dtu24.npz")
    direct, knn, f = graph_controls(d, gsn)
    saved = Network.load(j / "network_1000.npz")
    raw = Network.load(d / "direct_online.npz")
    for folder, model, degree, models in [
        (
            j,
            j / "gs_model/gs_1000.ply",
            1,
            {"joint4": (saved, 4), "joint8": (saved, 8), "joint12": (saved, 12)},
        ),
        (
            d,
            c["workspace"] / c["model"],
            3,
            {
                "GSN4": (gsn, 4),
                "GSN8": (gsn, 8),
                "GSN12": (gsn, 12),
                "direct8": (direct, 8),
                "direct_online8": (raw, 8),
                "knn8": (knn, 8),
                "cosine": (None, 0),
            },
        ),
    ]:
        m = from_ply(model, degree)
        check = {}
        fun = build(folder)
        if folder == j:
            s, _, _ = inputs(dict(c, model=str(model.resolve())))
            assert np.array_equal(-m.get_snn_thresholds[:, 0].cpu().numpy(), saved.Bn)
            assert np.count_nonzero(m.get_snn_sh_weights.cpu().numpy()) > 0
            a = draw(cams[0], m)
            m.get_snn_thresholds.zero_()
            m.get_snn_sh_weights.zero_()
            b = draw(cams[0], m)
            check["zero_snn_max_diffs"] = {
                k: float((a[k] - b[k]).abs().max())
                for k in ("render", "rend_alpha", "rend_fcf_dist", "rend_fgt_dist")
            }
        else:
            s = scene
        for cam in cams:
            pkg = draw(cam, m)
            name = cam.image_name
            img = (
                cv2.imread(str(c["workspace"] / "images_undistorted" / name))[
                    :, :, ::-1
                ]
                .astype("f4")
                .transpose(2, 0, 1)
                / 255
            )
            rgb = pkg["render"].cpu().numpy().clip(0.0, 1.0)
            psnr = float(-10 * np.log10(np.mean((img - rgb) ** 2)))
            v = next(v for v in views if v[0] == name)
            _, _, h = project(fun, s, v, 10)
            alpha = np.bincount(
                h["pix"],
                weights=h["w"],
                minlength=pkg["rend_alpha"][0, 5::10, 5::10].numel(),
            )
            err = np.abs(
                alpha - pkg["rend_alpha"][0, 5::10, 5::10].cpu().numpy().ravel()
            )
            check[name] = {
                "rgb_psnr": psnr,
                "alpha_mae": float(err.mean()),
                "alpha_p99": float(np.quantile(err, 0.99)),
            }
        print(folder, check, flush=True)
        ids = np.load(folder / (task["views"][0] + ".npz"))["ids"]
        seeds = [int(ids[y, x]) for clicks in task["clicks"] for x, y in clicks]
        metrics = {}
        for name, (net, k) in models.items():
            colors = np.zeros((m.num_points, len(seeds)), "f4")
            for i, seed in enumerate(seeds):
                colors[get_mask(net, seed, k, f), i] = 1.0
            results = []
            for ci, cam in enumerate(cams):
                masks = []
                for obj in task["targets"]:
                    mask = np.zeros((cam.image_height, cam.image_width), "u1")
                    cv2.fillPoly(mask, [np.array(obj[1 + ci], dtype=np.int32)], 1)
                    masks.append(mask.astype(bool))
                ious = []
                for a in range(0, len(seeds), 3):
                    color = torch.as_tensor(colors[:, a : a + 3].copy(), device="cuda")
                    pred = draw(cam, m, color)["render"].cpu().numpy() >= 0.5
                    for t, sel in enumerate(pred):
                        truth = masks[(a + t) // 5]
                        ious.append(float((truth & sel).sum() / (truth | sel).sum()))
                results.append(ious)
            metrics[name] = results
            print(
                name,
                "mean",
                np.round(np.mean(results, axis=1), 4),
                "cross",
                np.round(np.array(results[1]).reshape(-1, 5).mean(1), 4),
                flush=True,
            )
        (folder / "cuda.json").write_text(
            json.dumps(dict(validation=check, ious=metrics), indent=2)
        )


if __name__ == "__main__":
    run(config(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
