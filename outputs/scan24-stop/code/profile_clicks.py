"""Time a single pixel -> visible mask, with the original renderer, no batching."""

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from binary import Graph
from cuda_check import from_ply, mkcam
from dtu_scene import config, inputs
from extra import fixed12
from fit import Evidence, fit, gates
from native import Fast, FastGraph
from pulse import Network

HERE = Path(__file__).resolve().parent
METHODS = [
    "fixed12_085",
    "knn_safe",
    "ray_views",
    "ray_safe",
    "ray_safe_BW",
    "ray_check",
]
SCENES = [
    "scan24",
    "south",
    "dtu15",
    "dtu23",
    "kitchen",
    "train",
    "scan97",
    "control24",
]


def engines(root, work, name):
    folder = work if name == "scan24" else work / "more" / name
    ev = Evidence(folder / "data", "ray")
    f, q = fixed12(folder / "obs")
    gs = {
        "fixed12_085": Graph.compile(gates(f, q >= 0.85)),
        "ray_views": Graph.compile(gates(ev.net, ev.score("views") >= 0.8)),
    }
    for k in ("knn_safe", "ray_safe"):
        gs[k] = Graph.load(
            root / "deploy" / (k + ".npz")
            if name == "scan24"
            else root / "transfer" / name / (k + "_graph.npz")
        )
    gs["ray_check"] = Graph.load(root / "conflict" / name / "ray_check_graph.npz")
    bw = (
        Network.load(root / "models" / "ray_safe_BW.npz")
        if name == "scan24"
        else fit(ev.net, ev.score("votes") >= 0.75, "BW")[0]
    )
    fn = {k: FastGraph(g).click for k, g in gs.items()}
    fn["ray_safe_BW"] = Fast(bw).click
    return fn


@torch.no_grad()
def profile(root, work, out, name, repeat, local, rows, blocking_subset):
    start = time.perf_counter()
    folder = work if name == "scan24" else work / "more" / name
    c = config(HERE / "dtu24.json" if name == "scan24" else folder / "config.json")
    if local is not None and name in ("scan24", "control24"):
        c["workspace"] = local.resolve()
    _, feat, views = inputs(c)
    from core.renderer import render

    model = from_ply(c["workspace"] / c["model"], 3)
    assert np.array_equal(model._semantic.cpu().numpy(), feat)
    cams = {int(Path(v[0]).stem): v for v in views}
    bg = torch.zeros(3, device="cuda")
    pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0, debug=False)
    fn = engines(root, work, name)
    rgb = torch.zeros((len(feat), 3), dtype=torch.float32, device="cuda")
    assert set(fn) == set(METHODS)
    active_methods = (
        ["fixed12_085", "knn_safe", "ray_safe"] if blocking_subset else METHODS
    )

    def project(ids, cam):
        rgb.zero_()
        rgb.index_fill_(0, torch.as_tensor(ids, device="cuda", dtype=torch.long), 1.0)
        img = render(cam, model, pipe, bg, override_color=rgb)["render"][0]
        # Synchronous D2H transfer includes completion of the render and threshold.
        return (img >= 0.5).cpu().numpy()

    for src in sorted({int(q["src"]) for q in rows}):
        qsets = {
            k: [r for r in rows if r["method"] == k and int(r["src"]) == src]
            for k in active_methods
        }
        qs = qsets["ray_safe"]
        dest = int(qs[0]["view"])
        pick = np.load(folder / "obs" / f"pick{src}.npz")["ids"]
        source, cam = [mkcam(c["workspace"], cams[i]) for i in [src, dest]]
        n = len(qs)
        base = out / f"{name}_{src}"
        xy = [(int(q["x"]), int(q["y"])) for q in qs]
        if blocking_subset:
            reference = out.parent / "raw" / f"{name}_{src}_masks.npz"
            with np.load(reference) as z:
                b = {k: z["dst_" + k] for k in active_methods}
            for k in active_methods:
                for j, (x, y) in enumerate(xy):
                    row = qsets[k][j]
                    assert (x, y, int(pick[y, x]), dest) == tuple(
                        int(row[t]) for t in ("x", "y", "seed", "view")
                    )
        else:
            a, b = {}, {}
            for k in active_methods:
                p = (
                    work / "conflict" / name / f"{k}_{src}.npz"
                    if k == "ray_check"
                    else (
                        work / "scores" / "predictions" / f"{k}_{src}.npz"
                        if name == "scan24"
                        else folder / "result" / (k + ".npz")
                    )
                )
                expect = np.load(p)["bits"]
                assert len(qsets[k]) == len(expect) == n
                a[k], b[k] = [], []
                for j, (x, y) in enumerate(xy):
                    row = qsets[k][j]
                    seed = int(pick[y, x])
                    assert (x, y, seed, dest) == tuple(
                        int(row[t]) for t in ("x", "y", "seed", "view")
                    )
                    assert seed >= 0
                    ids, ends, _ = fn[k](seed)
                    assert len(ids) == int(row["count"]) and len(ends) - 1 == int(
                        row["depth"]
                    ), (name, k, j, len(ids), row)
                    a[k].append(np.packbits(project(ids, source), axis=1))
                    pred = np.packbits(project(ids, cam), axis=1)
                    b[k].append(pred)
                    assert np.array_equal(pred, expect[j]), (
                        name,
                        k,
                        j,
                        np.sum(pred != expect[j]),
                    )
            np.savez_compressed(
                str(base) + "_masks.npz",
                **{"src_" + k: np.stack(v) for k, v in a.items()},
                **{"dst_" + k: np.stack(v) for k, v in b.items()},
            )
            print(
                name,
                src,
                n,
                "mask & seed consistency passed",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
        runs = []
        rng = np.random.default_rng(2491 + src + SCENES.index(name) * 101)
        cases = [(j, k) for j in range(n) for k in active_methods]
        for j, k in cases[:24]:
            x, y = xy[j]
            project(fn[k](int(pick[y, x]))[0], cam)
        torch.cuda.synchronize()
        gc.collect()
        gc.disable()
        wall = time.perf_counter_ns
        cpu = time.process_time_ns
        try:
            for cycle in range(repeat):
                rng.shuffle(cases)
                for j, k in cases:
                    x, y = xy[j]
                    decode = fn[k]
                    t0 = wall()
                    c0 = cpu()
                    u = wall()
                    ids, _, _ = decode(int(pick[y, x]))
                    v = wall()
                    mask = project(ids, cam)
                    c1 = cpu()
                    t1 = wall()
                    runs.append((cycle, j, k, t1 - t0, c1 - c0, v - u))
                    if cycle in (0, repeat - 1):
                        assert np.array_equal(np.packbits(mask, axis=1), b[k][j])
                if cycle in (0, 4, repeat - 1):
                    print(
                        name,
                        src,
                        cycle + 1,
                        "median ms",
                        round(float(np.median([r[3] for r in runs])) / 1e6, 4),
                        "elapsed s",
                        round(time.perf_counter() - start, 1),
                        flush=True,
                    )
        finally:
            gc.enable()
        with open(str(base) + "_raw.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "repeat",
                    "click",
                    "method",
                    "wall_ns",
                    "process_cpu_ns",
                    "pick_decode_ns",
                ]
            )
            w.writerows(runs)
    assert np.array_equal(model._semantic.cpu().numpy(), feat)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path, help="intermediate root made by run.sh all")
    ap.add_argument("out", type=Path)
    ap.add_argument("--results", type=Path, default=HERE.parent)
    ap.add_argument("--repeat", type=int, default=15)
    ap.add_argument("--local24", type=Path, default=None)
    ap.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    ap.add_argument("--blocking-subset", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.blocking_subset:
        import ctypes as ct

        flags, active = ct.c_uint(), ct.c_int()
        if (
            ct.CDLL("libcuda.so.1").cuDevicePrimaryCtxGetState(
                0, ct.byref(flags), ct.byref(active)
            )
            != 0
            or not active.value
            or flags.value & 7 != 4
        ):
            ap.error("Invoke blocking_wait.py to set the CUDA context.")

    assert args.repeat > 0
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(config(HERE / "dtu24.json")["project"]))
    torch.set_num_threads(1)
    settings = dict(
        cpu=next(
            x.split(":")[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        ),
        gpu=torch.cuda.get_device_name(),
        logical_cpus=os.cpu_count(),
        affinity=sorted(os.sched_getaffinity(0)),
        torch=torch.__version__,
        repeat=args.repeat,
        methods=["fixed12_085", "knn_safe", "ray_safe"]
        if args.blocking_subset
        else METHODS,
        wait="blocking" if args.blocking_subset else "default",
        torch_threads=torch.get_num_threads(),
        wall_clock=vars(time.get_clock_info("perf_counter")),
        cpu_clock=vars(time.get_clock_info("process_time")),
        start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (args.out / "machine.json").write_text(json.dumps(settings, indent=2) + "\n")
    rows = list(csv.DictReader(open(args.results / "metrics" / "all_clicks.csv")))
    for name in args.scenes:
        profile(
            args.results,
            args.work,
            args.out,
            name,
            args.repeat,
            args.local24,
            [r for r in rows if r["scene"] == name],
            args.blocking_subset,
        )
    print("PROFILE OK", flush=True)


if __name__ == "__main__":
    main()
