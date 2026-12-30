"""Compare an exact 3D winner readout and composited frozen features. Only
the geometries are changed between U14/X15 and only the inherited feature
vectors are changed between D15/U15. No ground truth enters rendering."""

from data15 import FIELDS, SCENES, SimpleNamespace, V, Z, cameras, meta, ply, sha
from cuda_check import from_ply, mkcam
from render9_backend import overlay
from probes15 import M, channel_scores, coordinates, lookup, norm
from frozen15 import dst
from grid7 import plan
from common15 import read, savecsv
import gc
import time
import sys
import json
import numpy as np
import torch

L = dst.parent / "root/fixed"


def paths(sc, t, version):
    base = {"U14": V / "ply", "X15": L, "U15": Z / "ply", "D15": Z / "ply", "R15": Z / "ply"}[version]
    return base / sc / (t + ".ply")


def stamp(sc, t, version):
    return M / f"fields/{sc}_{t}_{version}.csv"


def peak(sc, t, v, version):
    kind = "U15" if version in ("D15", "R15") else version
    return dst / f"peaks/{kind}/{sc}_{t}_{v}.npz"


def scene_field(sc, t, version):
    path = paths(sc, t, version)
    _, a = ply(path)
    info = meta(path)
    assert info["scene"] == sc and info["teacher"] == t
    m = from_ply(path, 3)
    f = m._semantic
    assert not f.requires_grad and tuple(f.shape) == (info["n"], 32)
    assert sha(f.cpu().numpy()) == info["feature_sha"]
    if version != "U14":
        old = paths(sc, t, "U14")
        assert meta(old)["ply_sha"] == info["source"]
        if version == "X15":
            assert meta(old)["feature_sha"] == info["feature_sha"]
        if version in ("D15", "U15", "R15"):
            parent = np.load(path.with_suffix(".parent.npy"))
            assert sha(parent) == info["parent_sha"] and len(f) == len(parent)
            if version == "D15":
                _, x = ply(old)
                new = x[parent, 61:93].copy()
                lift = json.loads((Z / f"metrics/{sc}_{t}_lift.json").read_text())
                assert sha(new) == lift["old"]
                m._semantic = torch.from_numpy(new).cuda()
                info["feature_sha"] = lift["old"]
            else:
                assert (
                    info["feature_sha"]
                    == json.loads((Z / f"metrics/{sc}_{t}_lift.json").read_text())["frozen"]
                )
    if version == "R15":
        from reobserve15 import counter

        temp = counter(sc, t, a, f.cpu().numpy(), cameras(sc)[4])
        m._semantic = torch.from_numpy(temp).cuda()
        info["feature_sha"] = sha(temp)
    return info, m


def available(sc, t, ver):
    return paths(sc, t, ver).with_suffix(".json").exists() and all(
        peak(sc, t, v, ver).exists() for v in plan[sc]["test"]
    )


@torch.no_grad()
def evaluate(fn, sc, t, ver, hybrid=False):
    arrival = time.monotonic()
    source_ver = "U15" if ver in ("D15", "R15") else ver
    info, m = scene_field(sc, t, ver)
    expected = {int(r["view"]): r for r in read(Z / f"history/proof/{sc}_{t}_{source_ver}.csv")}
    views = plan[sc]["test"]
    root, inputs, _, held, train, _ = cameras(sc)
    assert set(views) <= set(held) and set(views).isdisjoint(train)
    maps, qs = coordinates(sc)
    reference = {}
    weighted = {}
    peaked = {}
    proof = []
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
    u14 = json.loads((V.parent / f"gsn-v10/models/general10/proof/{sc}_safe_{t}_alpha.json").read_text())
    for v in views:
        obs = maps[v]
        c = mkcam(root, inputs[v])
        c._semantic_cpu = c._semantic_cuda_cache = torch.zeros((32, *obs["hw"]), device="cuda")
        out = fn(c, m, pipe, bg)
        alpha = out["rend_alpha"][0]
        adigest = sha(alpha.cpu().numpy())
        if ver == "U14":
            assert adigest == u14["views"][str(v)], (sc, t, v, adigest, u14["views"][str(v)])
        with np.load(peak(sc, t, v, ver)) as p:
            ids = p["ids"]
        assert expected[v]["id_sha"] == sha(ids) and expected[v]["ply_sha"] == info["ply_sha"]
        iy = torch.from_numpy(obs["idx"]).cuda()
        composite = torch.index_select(out["frozen_render"].view(32, -1), 1, iy).T
        assert composite.shape == (len(iy), 32) and torch.isfinite(composite).all()
        weighted[v] = norm(composite.cpu())
        win = torch.from_numpy(ids.ravel()[obs["idx"]].astype("i8")).cuda()
        feats = m._semantic[win.clamp_min(0)]
        feats[win < 0] = 0
        peaked[v] = norm(feats.cpu())
        with np.load(dst / f"held/{t}/{sc}/{v}.npz") as x:
            assert tuple(x["hw"]) == tuple(obs["hw"])
            reference[v] = lookup(torch.from_numpy(x["grid"]), obs)
        proof.append(
            dict(
                scene=sc,
                teacher=t,
                mode=ver,
                view=v,
                pixels=len(iy),
                pixel_sha=obs["digest"],
                geometry=info["geometry_sha"],
                feature=info["feature_sha"],
                alpha=adigest,
                ids=sha(ids),
                composite=sha(weighted[v].numpy()),
                winner=sha(peaked[v].numpy()),
                teacher_grid=sha(reference[v].numpy()),
                total_alpha=float(alpha.mean()),
                contribution=float(composite.norm(dim=1).mean()),
            )
        )
        del c, out, alpha, iy, win, feats, composite
    del m
    if hybrid:
        a = channel_scores(
            t, sc, maps, qs, {ver + "_alpha_to_peak": peaked}, reference, queries_override=weighted
        )
        b = channel_scores(
            t, sc, maps, qs, {ver + "_peak_to_alpha": weighted}, reference, queries_override=peaked
        )
        prior = read(M / f"fieldproof/{sc}_{t}_{ver}.csv")
        for old, now in zip(prior, proof, strict=True):
            assert all(
                old[k] == str(now[k])
                for k in (
                    "scene",
                    "teacher",
                    "view",
                    "pixels",
                    "pixel_sha",
                    "geometry",
                    "alpha",
                    "ids",
                    "teacher_grid",
                    "feature",
                    "composite",
                    "winner",
                )
            )
        savecsv(M / f"hybrid/{sc}_{t}_{ver}.csv", a + b)
        print(
            "seed versus readout",
            sc,
            t,
            ver,
            len(a + b),
            round(time.monotonic() - arrival, 2),
            flush=True,
        )
        return
    results = channel_scores(
        t, sc, maps, qs, {ver + "_alpha": weighted, ver + "_peak": peaked}, reference
    )
    if ver in ("U15", "R15"):
        prior = read(M / f"fieldproof/{sc}_{t}_D15.csv")
        for before, now in zip(prior, proof, strict=True):
            assert all(
                before[k] == str(now[k])
                for k in (
                    "scene",
                    "teacher",
                    "view",
                    "pixels",
                    "pixel_sha",
                    "geometry",
                    "alpha",
                    "ids",
                    "teacher_grid",
                )
            )
    savecsv(M / f"fieldproof/{sc}_{t}_{ver}.csv", proof)
    savecsv(stamp(sc, t, ver), results)
    print(
        sc,
        t,
        ver,
        len(results),
        round(time.monotonic() - arrival, 2),
        round(torch.cuda.max_memory_reserved() / 2**20),
        flush=True,
    )


def run(check=False):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        1.85 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fn = overlay()
    tasks = [(sc, t, v) for sc in SCENES for t in FIELDS for v in ("U14", "X15", "D15", "U15")]
    while tasks:
        pending = []
        for j in tasks:
            if stamp(*j).exists():
                continue
            if not available(*j):
                pending.append(j)
                continue
            evaluate(fn, *j)
            gc.collect()
            torch.cuda.empty_cache()
        tasks = pending
        if tasks and check:
            break
        if tasks:
            time.sleep(5)
    print("remaining", len(tasks), flush=True)


if __name__ == "__main__":
    run("--current" in sys.argv)
