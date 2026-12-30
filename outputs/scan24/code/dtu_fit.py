"""Fit GSN to a trained FHGS scene. All prompt splits are disjoint in PLY row ID."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dtu_scene import config
from gsn import GSN
from pulse import Network


def measure(net, seeds, f, hops, targets, mode="sum"):
    scores = []
    for s in seeds[:24]:
        net.click(int(s), hops)
    for s in seeds:
        start = time.perf_counter_ns()
        if mode == "max":
            # Direct-edge baseline. No temporal state, one strong input is required.
            seen = {int(s)}
            waves = [[int(s)]]
            read = 0
            for _ in range(hops):
                new = []
                for j in waves[-1]:
                    for e in range(int(net.row[j]), int(net.row[j + 1])):
                        read += 1
                        i = int(net.dst[e])
                        if i not in seen and net.W[e] + net.Bn[i] >= 0:
                            seen.add(i)
                            new.append(i)
                if not new:
                    break
                waves.append(new)
        else:
            waves, read = net.click(int(s), hops)
        ms = (time.perf_counter_ns() - start) / 1e6
        ids = [i for wave in waves[1:] for i in wave]
        tp = int(np.sum(f[ids] @ f[s] >= 0.85))
        scores.append((len(ids), tp, len(waves) - 1, read, ms))
    arr = np.array(scores)
    n, hit, depth, reads, ms = arr.T
    return dict(
        prompts=len(seeds),
        reachable_positive=int(targets),
        selected=int(n.sum()),
        teacher_match=int(hit.sum()),
        precision=float(hit.sum() / max(1, n.sum())),
        recall=float(hit.sum() / max(1, targets)),
        f1=float(2 * hit.sum() / max(1, targets + n.sum())),
        singleton=float(np.mean(n == 0)),
        chain=float(np.mean(depth >= 2)),
        nodes_p50=float(np.median(n + 1)),
        nodes_p95=float(np.quantile(n + 1, 0.95)),
        reads_p50=float(np.median(reads)),
        ms_p50=float(np.median(ms)),
        ms_p95=float(np.quantile(ms, 0.95)),
    )


def reachable(net, seeds, f, hops):
    # Same set of candidates for all ablations.
    total = 0
    for s in seeds:
        cur = np.array([s])
        for _ in range(hops):
            a = net.row[cur]
            n = net.row[cur + 1] - a
            block = np.repeat(a - n.cumsum() + n, n) + np.arange(n.sum())
            cur = np.union1d(cur, net.dst[block])
        total += np.sum(f[cur[cur != s]] @ f[s] >= 0.85)
    return int(total)


def run(c, out):
    p = c["gsn"]
    torch.set_num_threads(6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(p["random_seed"])
    sc = np.load(out / "scene.npz")
    xyz, f = sc["xyz"], sc["f"]
    n = len(xyz)
    g = np.load(out / "graph.npz")
    # The contact is a product of endpoint opacities. Square root restores a per-node scale.
    x = [
        torch.as_tensor(a, device=device)
        for a in (xyz, f, g["src"], g["dst"], np.sqrt(g["h"]))
    ]
    model = GSN(*x, degree=p["sh_degree"], decay=p["decay"])
    frozen = model.f.cpu().numpy().copy()
    frozen.setflags(write=False)
    s, d = model.s.cpu().numpy(), model.d.cpu().numpy()
    code = np.minimum(s, d) * n + np.maximum(s, d)
    order = np.argsort(code, kind="stable")
    keys = code[order]
    idx = []
    population = []
    start = time.perf_counter()
    for i in range(json.loads((out / "scene.json").read_text())["views"]):
        with np.load(out / f"view{i:02}.npz") as a:
            ids = a["ids"].ravel()
            population.append(ids[ids >= 0])
            k = a["key"]
            pos = np.searchsorted(k, keys)
            event = order[k[np.minimum(pos, len(k) - 1)] == keys]
            idx.append(torch.as_tensor(event, device=device))
    print(
        "contacts per pass",
        sum(map(len, idx)),
        "join seconds",
        time.perf_counter() - start,
        flush=True,
    )
    start = time.perf_counter()
    for ep in range(p["direction_passes"]):
        for ids in idx:
            model.observe_directions(ids, lr=1.0)
        with torch.no_grad():
            logits = model.logits()
            print(
                "pass",
                ep + 1,
                "BCE",
                float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, model.target
                    )
                ),
                "directions nonzero",
                int(model.B.norm(dim=1).count_nonzero()),
                flush=True,
            )
    fit_seconds = time.perf_counter() - start
    np.save(out / "M.npy", model.B.detach().cpu().numpy())
    all_seeds = np.unique(np.concatenate(population))
    sample = rng.permutation(all_seeds)
    train_n, val_n, test_n = [p[k] for k in ("updates", "calibration", "evaluation")]
    train, val, test = (
        sample[:train_n],
        sample[train_n : train_n + val_n],
        sample[train_n + val_n : train_n + val_n + test_n],
    )
    if len(test) != test_n:
        raise ValueError("not enough distinct visible seeds")
    np.savez(out / "prompts.npz", train=train, calibration=val, test=test)
    hops = p["hops"]
    raw = model.compile_graph(0, 1)
    nv = reachable(raw, val, frozen, hops)
    nt = reachable(raw, test, frozen, hops)
    print("validation/test reachable positives", nv, nt, flush=True)
    best = []
    for mix in (0.0, 0.25, 0.50, 1.0):
        net = model.compile_graph(mix, 1)
        candidates = []
        for threshold in (0.08, 0.12, 0.18, 0.24, 0.32, 0.4):
            net.Bn.fill(-threshold)
            score = measure(net, val, frozen, hops, nv)
            candidates.append((score["f1"], mix, threshold))
        best.append(max(candidates))
    print("calibration F1/mix/threshold", best, flush=True)
    _, mix, thr = max(best[1:])
    trained = model.compile_graph(mix, 1)
    trained.Bn.fill(-thr)
    initial = Network(
        trained.row, trained.dst, trained.W.copy(), trained.Bn.copy(), trained.decay
    )
    start = time.perf_counter()
    for seed in train:
        trained.observe(int(seed), frozen, hops)
    update_seconds = time.perf_counter() - start
    stats = dict(
        device=device,
        visible=len(all_seeds),
        fit_seconds=fit_seconds,
        update_seconds=update_seconds,
        changes_Bn=int(np.sum(trained.Bn != initial.Bn)),
        changes_W=int(np.sum(trained.W != initial.W)),
        calibration=best,
        mix=mix,
        threshold=thr,
    )
    print(stats, flush=True)
    for name, (_, b, t) in zip(["feature_only", "mix25", "mix50", "sh_only"], best):
        net = model.compile_graph(b, 1)
        net.Bn.fill(-t)
        stats[name] = measure(net, test, frozen, hops, nt)
        print(name, stats[name], flush=True)
    for name, mode, decay in [
        ("trained", "sum", p["decay"]),
        ("no_memory", "sum", 0.0),
        ("max_input", "max", 0.0),
    ]:
        net = Network(trained.row, trained.dst, trained.W, trained.Bn, decay)
        stats[name] = measure(net, test, frozen, hops, nt, mode)
        print(name, stats[name], flush=True)
    stats["frozen"] = bool(
        np.array_equal(f, sc["f"]) and np.array_equal(frozen, model.f.cpu().numpy())
    )
    trained.save(out / "dtu24.npz")
    again = Network.load(out / "dtu24.npz")
    assert all(
        again.click(int(seed), hops) == trained.click(int(seed), hops) for seed in test
    )
    (out / "results.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run(config(sys.argv[1]), Path(sys.argv[2]))
