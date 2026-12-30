"""Use the actual GaussianNeurons COLMAP reader and FHGS PLY. Source data stay read-only."""

import ctypes as ct
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation
from scipy.special import expit

from rays import merge, pairs, select_by_source

HERE = Path(__file__).resolve().parent
HIT = np.dtype([("pix", "i4"), ("id", "i4"), ("a", "f4"), ("w", "f4")])


def config(path):
    c = json.loads(Path(path).read_text())
    for key in ["project", "input_path", "workspace"]:
        c[key] = Path(c[key]).expanduser().resolve()
    return c


def inputs(c):
    sys.path.insert(0, str(c["project"]))
    from libs.colmap.colmap import read_cameras_binary, read_images_binary

    root = c["workspace"]
    path = root / c["model"]
    a = PlyData.read(str(path))["vertex"].data

    def get(k, n):
        return np.stack([a[k + str(i)] for i in range(n)], axis=1)

    f = get("semantic_", 32)
    assert np.isfinite(f).all() and np.all(np.linalg.norm(f, axis=1) > 1e-8)
    xyz = np.stack([a[k] for k in "xyz"], 1)
    axes = (
        Rotation.from_quat(get("rot_", 4)[:, [1, 2, 3, 0]]).as_matrix()[:, :, :2]
        * np.exp(get("scale_", 2).astype(float))[:, None, :]
    )
    opacity = expit(a["opacity"].astype(float))
    assert (
        np.isfinite(xyz).all()
        and np.isfinite(axes).all()
        and np.isfinite(opacity).all()
    )
    cameras, images = (
        read_cameras_binary(root / "cameras.bin"),
        read_images_binary(root / "images.bin"),
    )
    views = []
    for im in sorted(images.values(), key=lambda x: x.name):
        cam = cameras[im.camera_id]
        assert cam.model == "PINHOLE"
        views.append(
            (
                im.name,
                int(cam.width),
                int(cam.height),
                cam.params,
                im.qvec2rotmat(),
                im.tvec,
            )
        )
    return (xyz, axes, opacity), f, views


def build(out):
    so = (out / "hits.so").resolve()
    subprocess.run(
        [
            "g++",
            "-O3",
            "-fPIC",
            "-std=c++17",
            "-shared",
            str(HERE / "hits.cpp"),
            "-o",
            str(so),
        ],
        check=True,
    )
    fun = ct.CDLL(str(so)).render
    fun.restype = ct.c_longlong
    fun.argtypes = (
        [ct.c_void_p] * 2
        + [ct.c_int] * 4
        + [ct.c_double] * 4
        + [ct.c_void_p] * 3
        + [ct.c_longlong]
    )
    return fun


def render(fun, scene, view, step=4, records=True):
    xyz, axes, op = scene
    name, w, h, K, R, t = view
    if not 1 <= step <= min(w, h):
        raise ValueError("invalid stride")
    center = xyz @ R.T + t
    data = np.ascontiguousarray(
        np.column_stack([center, axes[:, :, 0] @ R.T, axes[:, :, 1] @ R.T, op]),
        dtype="f8",
    )
    order = np.argsort(center[:, 2], kind="stable").astype("i4")
    shape = tuple((np.array([h, w]) - 1 - step // 2) // step + 1)
    cap = int(np.prod(shape) * 24) if records else 0
    while True:
        ids = np.full(shape, -1, "i4")
        weights = np.zeros(shape, "f4")
        hits = np.empty(cap, HIT)
        k = fun(
            data.ctypes.data,
            order.ctypes.data,
            len(center),
            w,
            h,
            step,
            *K[:2],
            K[2] - 0.5,
            K[3] - 0.5,
            ids.ctypes.data,
            weights.ctypes.data,
            hits.ctypes.data if records else None,
            cap,
        )
        if not records:
            return ids, weights, None
        if k <= cap:
            hits = hits[:k]
            return ids, weights, hits[np.argsort(hits["pix"], kind="stable")]
        cap = k


def check_image(c, name):
    import cv2

    def small(path):
        im = cv2.imread(str(path), 0)
        if im is None:
            raise FileNotFoundError(path)
        return cv2.resize(im, (100, 80), interpolation=3).ravel()

    x = small(c["input_path"] / name)
    y = small(c["workspace"] / "images" / name)
    sim = float(np.corrcoef(x, y)[0, 1])
    if not sim > 0.95:
        raise ValueError(f"wrong image correspondence {name} {sim}")
    return sim


def prepare(c, out):
    import cv2

    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    p = c["gsn"]
    scene, f, views = inputs(c)
    xyz = scene[0]
    n = len(xyz)
    fun = build(out)
    print(
        "Model",
        c["model"],
        "n",
        n,
        "views",
        len(views),
        "features",
        f.shape,
        flush=True,
    )
    np.savez(out / "scene.npz", xyz=xyz, f=f)

    def project(ix):
        view = views[ix]
        name = view[0]
        corr = check_image(c, name)
        ids, weights, h = render(fun, scene, view, p["stride"])
        key, g = pairs(
            h["pix"], h["id"].astype("i8"), h["a"].astype("f8"), n, p["span"]
        )
        np.savez(
            out / f"view{ix:02}.npz",
            key=key,
            g=g.astype("f4"),
            ids=ids,
            weights=weights,
            name=name,
        )
        if name in p["examples"]:
            full, w, _ = render(fun, scene, view, 1, False)
            np.savez(out / (name + ".npz"), ids=full, weights=w)
        print(
            name,
            "hits",
            len(h),
            "pairs",
            len(key),
            "covered",
            round(np.mean(ids >= 0), 5),
            "corr",
            round(corr, 6),
            flush=True,
        )
        return len(h), len(key), corr

    with ThreadPoolExecutor(max_workers=5) as pool:
        result = list(pool.map(project, range(len(views))))
    stats = {
        "views": len(views),
        "node_count": n,
        "hits": sum(r[0] for r in result),
        "min_image_correlation": min(r[2] for r in result),
        "projection_seconds": time.perf_counter() - start,
    }
    print(stats, flush=True)
    vs = []
    for i in range(len(views)):
        with np.load(out / f"view{i:02}.npz") as fr:
            vs.append((fr["key"], fr["g"]))
    key, g = merge(*(np.concatenate(x) for x in zip(*vs)))
    del vs
    s, d = np.divmod(key, n)
    ok = (s != d) & (np.linalg.norm(xyz[s] - xyz[d], axis=1) > 1e-8)
    key, g = key[ok], g[ok]
    s, d = np.divmod(key, n)
    print(
        "distinct pairs",
        len(key),
        "h quantiles",
        np.percentile(g, [0, 10, 50, 90, 99, 100]),
        flush=True,
    )
    src, dst, h = select_by_source(
        np.r_[s, d], np.r_[d, s], np.r_[g, g], p["out_degree"]
    )
    print("compact h quantiles", np.percentile(h, [0, 10, 50, 90, 99, 100]), flush=True)
    np.savez(out / "graph.npz", src=src, dst=dst, h=h)
    stats.update(
        pairs=len(key),
        edges=len(src),
        senders=len(np.unique(src)),
        scene_seconds=time.perf_counter() - start,
    )
    print(stats, flush=True)
    (out / "scene.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    prepare(config(sys.argv[1]), Path(sys.argv[2]))
