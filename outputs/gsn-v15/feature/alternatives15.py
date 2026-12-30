"""Paired transfer of two frozen feature extraction paths on U15 geometry.
No previous 3D vector fills holes, so even missing evidence is matched.
Compare on identical 15 train / 18 independent evaluation cameras.
"""

from field15 import paths, peak, stamp
from data15 import FIELDS, SCENES, SimpleNamespace, Z, cameras, meta, sha
from probes15 import M, channel_scores, coordinates, lookup, norm
from frozen15 import dst
from cuda_check import from_ply, mkcam
import gc
import json
import numpy as np
from render9_backend import overlay
from grid7 import plan
from common15 import read, savecsv
import time
import torch
from prepare_alternatives15 import alt
from lift15 import pull


def benchmark(sc, t):
    return M / f"alternatives/{sc}_{t}.csv"


@torch.no_grad()
def one(fn, sc, t):
    start = time.monotonic()
    root, inputs, _, held, train, _ = cameras(sc)
    views = plan[sc]["test"]
    assert set(views).issubset(held) and set(views).isdisjoint(train)
    checks = json.loads((Z / f"metrics/{sc}_{t}_lift.json").read_text())
    from rays15 import observations

    args = observations(sc, t)
    assert {k: sha(v) for k, v in args.items()} == checks["sha"]
    assert args["views"].tolist() == checks["views"] == train
    obs = args["peak"].max(0) > 0
    mode = {"sam1": "encoder_pca", "sam2": "native32", "dinov3": "native_pca", "radio": "plain_pca"}[t]
    ref_hashes = {
        int(row["view"]): row["projected"]
        for row in read(M / f"{t}_alternative.csv")
        if row["scene"] == sc
    }
    m = from_ply(paths(sc, t, "U15"), 3)
    cloud = meta(paths(sc, t, "U15"))
    assert sha(m._semantic.cpu().numpy()) == cloud["feature_sha"] == checks["frozen"]
    maps, qs = coordinates(sc)
    fixed = {int(r["view"]): r for r in read(M / f"fieldproof/{sc}_{t}_U15.csv")}
    out = []
    proof = []
    for label, folder, digest in [
        ("base", "grids32", {int(k): h for k, h in checks["inputs"].items()}),
        ("other", "alternatives", ref_hashes),
    ]:
        f, c = pull(dst / f"{folder}/{t}/{sc}", **args)
        assert c == digest and np.array_equal(np.any(f != 0, axis=1), obs)
        h = sha(f)
        replay_err = None
        if label == "base":
            (record,) = read(M / f"reobserve/{sc}_{t}.csv")
            assert record["frozen_sha"] == cloud["feature_sha"]
            # R15 retains the U15 sibling values. The single-call all-point
            # replay has a different vectorized reduction order for siblings.
            # Require byte-identical older points and report max sibling error.
            direct = m._semantic.cpu().numpy().copy()
            parent = np.load(paths(sc, t, "U15").with_suffix(".parent.npy"))
            n = checks["n0"]
            j = np.r_[parent[n:], np.arange(n, len(parent))]
            oldobs = obs.copy()
            oldobs[j] = False
            direct[oldobs] = f[oldobs]
            assert sha(direct) == record["temporary_sha"], (sc, t)
            replay_err = float(np.max(np.abs(f[obs] - direct[obs])))
            assert replay_err <= 1.0e-6
        m._semantic = torch.from_numpy(f).cuda()
        weighted = {}
        peaked = {}
        reference = {}
        for v in views:
            o = maps[v]
            cam = mkcam(root, inputs[v])
            cam._semantic_cpu = cam._semantic_cuda_cache = torch.zeros((32, *o["hw"]), device="cuda")
            proj = fn(
                cam,
                m,
                SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False),
                torch.zeros(3, device="cuda"),
            )
            assert sha(proj["rend_alpha"][0].cpu().numpy()) == fixed[v]["alpha"]
            weighted[v] = norm(proj["frozen_render"].view(32, -1)[:, o["idx"]].T.cpu())
            with np.load(peak(sc, t, v, "U15")) as p:
                ids = p["ids"]
            assert sha(ids) == fixed[v]["ids"]
            ix = ids.flat[o["idx"]]
            data = f[np.maximum(ix, 0)]
            data[ix < 0] = 0
            peaked[v] = norm(torch.from_numpy(data))
            with np.load(dst / f"held/{t}/{sc}/{v}.npz") as z:
                key = "encoder" if t == "sam1" else "native"
                grid = z["grid"] if label == "base" else alt(t, sc, z[key])
                reference[v] = lookup(torch.from_numpy(grid.astype("f4")), o)
            proof.append(
                dict(
                    scene=sc,
                    teacher=t,
                    setting="original" if label == "base" else mode,
                    view=v,
                    n=len(f),
                    observed=int(obs.sum()),
                    geometry=cloud["geometry_sha"],
                    field=h,
                    coverage=sha(obs),
                    ids=fixed[v]["ids"],
                    alpha=fixed[v]["alpha"],
                    teacher_grid=sha(reference[v].numpy()),
                    max_replay_error=replay_err,
                    ray_grids=sha(json.dumps(c, sort_keys=True).encode()),
                )
            )
            del proj, cam
        out += channel_scores(
            t,
            sc,
            maps,
            qs,
            {label + "_2d": reference, label + "_alpha": weighted, label + "_peak": peaked},
            reference,
        )
        del f, weighted, peaked, reference
    savecsv(M / f"alternative_proof/{sc}_{t}.csv", proof)
    savecsv(benchmark(sc, t), out)
    print(
        sc,
        t,
        mode,
        len(out),
        round(time.monotonic() - start, 2),
        round(torch.cuda.max_memory_reserved() / 2**20),
        flush=True,
    )


def main():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        1.7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    fn = overlay()
    todo = [(sc, t) for sc in SCENES for t in FIELDS]
    while todo:
        pending = []
        for sc, t in todo:
            if benchmark(sc, t).exists():
                continue
            if not stamp(sc, t, "R15").exists() or not (M / f"{t}_alternative.csv").exists():
                pending.append((sc, t))
                continue
            one(fn, sc, t)
            gc.collect()
            torch.cuda.empty_cache()
        todo = pending
        if todo:
            time.sleep(5)


if __name__ == "__main__":
    main()
