"""Rebuild the original evidence, matched controls and 15-view tokens at saved PLYs.

  python contacts_extended.py guided room 8500
  python contacts_extended.py guided scan97 10000

Temporary contact and per-camera files stay in samples/<iteration>/.build-*.
The final DONE marker is published after all arrays have passed basic checks.
The long-run config and stored initial semantic features are read-only.
"""
from pathlib import Path
import argparse
import csv
import gc
import hashlib
import json
import struct
import sys
import tempfile
import time
import zlib

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1]
RUN = OUT.parents[1] / "work/interactive"
LAB = OUT.parent / "gsn-lab"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wait_for_model(path, deadline):
    # The semantic companion is saved after the main model, protecting partial writes.
    companion = path.with_name(path.name.replace("gs_", "gs_semantic_"))
    if not path.exists() or not companion.exists():
        print("Waiting for", path, flush=True)
    while not (path.exists() and companion.exists() and path.stat().st_size > 0):
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(5)


def table_bytes(work, source, train, exclude):
    from compile_tokens import table
    manifest = json.loads((LAB / "tokens/manifest.json").read_text())[source.name]
    with np.load(source / "hypotheses.npz") as original:
        idx = np.arange(15,dtype=int) if source.name=="scan24" else original["idx"].astype(int)
    with np.load(work / "data/observations.npz") as obs:
        assert obs["views"].tolist() == train
        v = obs["views"][idx].tolist()
        assert len(v) == 15 and v == manifest["views"] and not set(v) & set(exclude)
        locations, conf = obs["locations"][idx], obs["conf"][idx]
    n = conf.shape[1]
    token = bytearray(struct.pack("<II", n, len(v)))
    for j, k in enumerate(v):
        with np.load(RUN / f"lab/{source.name}/grid{k}.npz") as original:
            frame = {name: original[name] for name in ("quality", "masks", "dims", "pts")}
        token.extend(table(frame, locations[j], conf[j]))
    payload = zlib.compress(token, 6)
    assert zlib.decompress(payload) == token
    (work / "tokens.bin").write_bytes(payload)
    # Only the original view indices are reusable. Old groups refer to different IDs.
    np.savez(work / "hypotheses.npz", idx=idx)
    return v


def sample(version, sc, folder, c, iteration, wait):
    from dtu_scene import prepare
    from observations import generate
    from evidence import collect
    source = RUN / "scenes" / sc
    if sc=='scan24':
        original=dict(train=json.loads((LAB/'tokens/manifest.json').read_text())[sc]['views'],pair=[23,43])
    else:
        original = json.loads((source / "meta.json").read_text())
    train, pair = original["train"], original["pair"]
    evaluation = pair + ([1, 14] if sc == "scan97" else [])
    training = json.loads((folder / "training.json").read_text())
    model = folder / "gs_model" / f"gs_{iteration}.ply"
    dest = folder / "samples" / str(iteration)
    done = dest / "DONE"
    if done.exists():
        stats = json.loads(done.read_text())
        assert stats["model_sha256"] == digest(model)
        print("Already complete", dest, flush=True)
        return
    if iteration not in training["checkpoints"]:
        raise ValueError(f"{iteration} absent from {folder}/training.json")
    wait_for_model(model, time.monotonic() + wait)
    c = dict(c, model=str(model))
    dest.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print("Reprojecting", version, sc, iteration, flush=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=dest) as folder_tmp:
        tmp = Path(folder_tmp)
        work = tmp / "result"
        work.mkdir()
        (work / "config.json").write_text(json.dumps(c, default=str, indent=2))
        (work / "scene").symlink_to(c["workspace"], target_is_directory=True)
        initial = digest(c["workspace"] / "points3d_with_features.ply")
        assert initial == training["init_sha256"]
        prepare(c, tmp / "contacts")
        contacts_s = time.perf_counter() - start
        # Do not mix extra test projections into the observation training list.
        generate(tmp / "obs", c, train, pair)
        if sc == "scan97":
            generate(tmp / "obs", c, [], [1, 14])
        observed_s = time.perf_counter() - start - contacts_s
        collect(tmp / "obs", (RUN.parent/'stop/masks' if sc=='scan24' else source/'masks'), tmp / "contacts", work / "data", train)
        evidence_s = time.perf_counter() - start - contacts_s - observed_s
        (work / "obs").mkdir()
        with np.load(tmp / "obs/scene.npz") as scene:
            n = len(scene["xyz"])
            assert scene["f"].shape == (n, 32)
            feature_hash = hashlib.sha256(scene["f"].tobytes()).hexdigest()
        (tmp / "obs/scene.npz").replace(work / "obs/scene.npz")
        for t in evaluation:
            name = f"pick{t}.npz"
            (tmp / "obs" / name).replace(work / "obs" / name)
            with np.load(work / "obs" / name) as fr:
                ids = fr["ids"]
                assert ids.min() >= -1 and ids.max() < n and (ids >= 0).any()
            if t not in pair:
                (work / name).symlink_to(Path("obs") / name)
        keys = []
        for graph in ["ray", "knn"]:
            with np.load(work / f"data/{graph}_base.npz") as net:
                rows = net["row"]
                keys.append(rows)
                assert len(rows) == n+1 and rows[-1] == len(net["dst"])
            with np.load(work / f"data/{graph}.npz") as ev:
                assert len(ev["ff"]) == rows[-1] and np.isfinite(ev["same"]).all()
        assert np.array_equal(*keys)
        token_views = table_bytes(work, source, train, evaluation)
        assert digest(c["workspace"] / "points3d_with_features.ply") == initial
        details = dict(name=sc, version=version, iteration=iteration, n=n, edges=int(rows[-1]),
                       pair=pair, train=train, token_views=token_views, eval_views=evaluation,
                       initial_sha256=initial, feature_sha256=feature_hash)
        (work / "meta.json").write_text(json.dumps(details, indent=2))
        stats = dict(version=version, scene=sc, iteration=iteration, n=n, edges=int(rows[-1]),
                     local_views=len(train), token_views=len(token_views),
                     local_test_overlap=" ".join(map(str, sorted(set(evaluation) & set(train)))),
                     model_sha256=digest(model), feature_sha256=feature_hash, initial_sha256=initial,
                     token_sha256=digest(work / "tokens.bin"), token_bytes=(work / "tokens.bin").stat().st_size,
                     persistent_bytes=sum(p.stat().st_size for p in work.rglob("*")
                                          if not p.is_symlink() and p.is_file()),
                     contacts_s=contacts_s, observed_s=observed_s, evidence_s=evidence_s,
                     seconds=time.perf_counter()-start)
        # Only publish artifacts produced in this temporary directory.
        for entry in work.iterdir():
            target = dest / entry.name
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
        for entry in work.iterdir():
            entry.rename(dest / entry.name)
        ready = tmp / "complete.json"
        ready.write_text(json.dumps(stats, indent=2))
        ready.replace(done)
    print("DONE", sc, iteration, n, "GS", int(rows[-1]), "edges", round(stats["seconds"], 2), "s", flush=True)


def update_table(folder, version, sc):
    rows = [json.loads(p.read_text()) for p in (folder / "samples").glob("*/DONE")]
    out = OUT / f"metrics/long_contacts_{version}_{sc}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda z: z["iteration"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("scene", choices=("room","scan97","truck","lounge","horse","garden","bonsai","scan24"))
    parser.add_argument("iterations", nargs="+", type=int)
    parser.add_argument("--wait", type=int, default=1800)
    args = parser.parse_args()
    folder = RUN / f"adaptive/{args.version}/{args.scene}"
    project = Path(json.loads((folder / "config.json").read_text())["project"])
    sys.path[:0] = [str(project), str(project / "libs")]
    from dtu_scene import config
    c = config(folder / "config.json")
    torch.set_num_threads(1)
    for it in args.iterations:
        sample(args.version, args.scene, folder, c, it, args.wait)
        update_table(folder, args.version, args.scene)
        gc.collect()
        torch.cuda.empty_cache()
