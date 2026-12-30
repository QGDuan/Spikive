"""Reproducible CPU diagnostics. Targets are teacher affinities, not segmentation labels."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gsn import GSN, label


def comparison(net, selected, mutual):
    scores = net.logits(mutual)[selected].detach()
    labels = net.target[selected]
    return "BCE %.5f  Brier %.5f  threshold agreement %.4f" % (
        F.binary_cross_entropy_with_logits(scores, labels),
        ((scores.sigmoid() - labels) ** 2).mean(),
        ((scores >= 0) == (labels >= 0.5)).float().mean(),
    )


def benchmark(circuit, seeds):
    results = []
    for seed in seeds[:16]:
        circuit.click(int(seed))
    for seed in seeds:
        start = time.perf_counter_ns()
        waves, read = circuit.click(int(seed))
        elapsed = time.perf_counter_ns() - start
        results.append((sum(map(len, waves)), len(waves) - 1, read, elapsed / 1e6))
    vals = np.array(results)
    print(
        "n, hops, reads, ms (p50 / p95 / max)",
        np.quantile(vals, [0.50, 0.95, 1.0], axis=0).round(5),
    )
    print(
        "only seed %.4f; >=2 hops %.4f"
        % ((vals[:, 0] == 1).mean(), (vals[:, 1] >= 2).mean())
    )
    return vals


@torch.no_grad()
def local_test(model, clicks, hops=4, current=None):
    loss, n, positive, chosen, correct = 0.0, 0.0, 0, 0, 0
    for seed in clicks.split(12):
        mask = F.one_hot(seed, len(model.f)).float()
        for _ in range(hops):
            mask = mask.index_add(1, model.d, mask[:, model.s]).clamp(max=1)
        mask.scatter_(1, seed[:, None], 0.0)
        y = label(model.f[seed] @ model.f.T)
        pred = model(seed, hops, current)
        loss += float((mask * (y - pred).square()).sum())
        n += float(mask.sum())
        positive += int(((y >= 0.5) & mask.bool()).sum())
        chosen += int((pred * mask).sum())
        correct += int(((y >= 0.5) & (pred * mask > 0)).sum())
    print(
        "seed affinity MSE %.4f  selected/positive/intersection %d/%d/%d"
        % (loss / n, chosen, positive, correct)
    )


def audit(circuit, prompts, features, hops):
    result = []
    for seed in prompts:
        start = time.perf_counter_ns()
        waves, reads = circuit.click(int(seed), hops)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        picked = [i for w in waves[1:] for i in w]
        positives = np.count_nonzero(features[picked] @ features[seed] >= 0.85)
        result.append((len(picked), positives, len(waves) - 1, reads, elapsed))
    return np.array(result)


def run(folder):
    torch.set_num_threads(6)
    rng = np.random.default_rng(42)
    data = dict(np.load(folder / "scene.npz"))
    graph = dict(np.load(folder / "graph.npz"))
    f = torch.tensor(data["f"], requires_grad=True)
    n = len(f)
    print("N", n, "E", len(graph["src"]))
    wide = dict(np.load(folder / "wide.npz"))

    def split(net):
        key = torch.minimum(net.s, net.d) * n + torch.maximum(net.s, net.d)
        return ((key * 2654435761) % 2147483647) % 5 == 0, key

    print("wide graph", len(wide["src"]))
    for degree in [0, 1, 3]:
        small = GSN(data["xyz"], f, **graph, degree=degree)
        test, keys = split(small)
        if degree != 1:
            small.distill(steps=70, mask=~test, smooth=0, power=None)
            print(
                "sparse, single-end, degree",
                degree,
                "train",
                comparison(small, ~test, False),
            )
            print(
                "sparse, single-end, degree",
                degree,
                "holdout",
                comparison(small, test, False),
            )
        teacher = GSN(data["xyz"], f, **wide, degree=degree)
        held, full_keys = split(teacher)
        assert not np.intersect1d(full_keys[~held].numpy(), keys[test].numpy()).size
        print(
            "train count",
            int((~held).sum()),
            "holdout in compact graph",
            int(test.sum()),
        )
        teacher.distill(mask=~held)
        with torch.no_grad():
            small.B.copy_(teacher.B)
        for mutual in (False, True):
            print(
                "wide, degree",
                degree,
                "mutual",
                mutual,
                "holdout",
                comparison(small, test, mutual),
            )
    model = GSN(data["xyz"], f, **graph)
    teacher = GSN(data["xyz"], f, **wide)
    start = time.perf_counter()
    losses = teacher.distill()
    with torch.no_grad():
        model.B.copy_(teacher.B)
    print(
        "full fit (s)",
        round(time.perf_counter() - start, 3),
        "edge loss",
        losses[0],
        losses[-1],
    )
    start = time.perf_counter()
    train_seeds = model.tune()
    print(
        "tune time (s)",
        round(time.perf_counter() - start, 3),
        "distinct prompts",
        len(train_seeds),
    )
    print(
        "V != 0",
        int((model.V != 0).sum()),
        "B changed",
        int(((model.B - teacher.B) != 0).any(1).sum()),
    )
    assert f.grad is None and torch.equal(f.detach(), torch.from_numpy(data["f"]))
    print(
        "frozen",
        f.grad is None,
        "threshold min/max",
        model.threshold.detach().aminmax(),
    )
    start = time.perf_counter()
    c = model.compile_graph()
    print("compile (s)", round(time.perf_counter() - start, 5))
    seeds = rng.choice(n, 1024, replace=False)
    print("GSN, combined")
    benchmark(c, seeds)
    print("Hard dense vs sparse")
    with torch.inference_mode():
        for chunk in np.array_split(seeds[:96], 8):
            pred = model(chunk, 4)
            for k, seed in enumerate(chunk):
                actual = set(i for wave in c.click(int(seed), 4)[0] for i in wave)
                truth = set(torch.where(pred[k] > 0)[0].tolist())
                assert actual == truth, (seed, len(actual), len(truth))
    print("96 passed")
    held = torch.tensor(seeds[~np.isin(seeds, train_seeds.numpy())][:240])
    print("unseen click prompts", len(held), "local diagnostics within 4 graph hops")
    for blend in (0.0, 0.5, 1.0):
        print("with shared tuned thresholds, SH fraction", blend)
        local_test(model, held, current=model.currents(blend))
    print("no current")
    local_test(model, held, current=torch.zeros_like(model.g))
    print("combined without threshold tuning, untuned B")
    with torch.no_grad():
        small.B.copy_(teacher.B)
    local_test(small, held)
    # The first 1024 clicks were used for exploration, and are excluded here.
    unused = np.setdiff1d(np.arange(n), np.r_[train_seeds.cpu().numpy(), seeds])
    validation = np.random.default_rng(43).choice(unused, 512, replace=False)
    final = np.random.default_rng(44).choice(
        np.setdiff1d(unused, validation), 1024, replace=False
    )
    choices = []
    for mix in (0.0, 0.25, 0.5, 1.0):
        candidates = []
        for gain in (1.0, 0.8, 0.6, 0.4):
            cc = model.compile_graph(mix, gain)
            stats = audit(cc, validation, model.f.numpy(), 4)
            score = int(2 * stats[:, 1].sum() - stats[:, 0].sum())
            candidates.append((score, mix, gain))
        choices.append(max(candidates))
    print("calibration: TP minus FP on 512 clicks, mix, threshold factor", choices)
    _, mix, gain = max(choices)
    calibrated = model.compile_graph(mix, gain)
    for score, blend, factor in choices:
        cc = model.compile_graph(blend, factor)
        stats = audit(cc, final, model.f.numpy(), 4)
        size, hit, hops, read, duration = stats.T
        print(
            "FINAL",
            blend,
            factor,
            "only seed",
            round(float(np.mean(size == 0)), 4),
            "2+ hops",
            round(float(np.mean(hops >= 2)), 4),
            "TP",
            int(hit.sum()),
            "FP",
            int((size - hit).sum()),
            "TP-FP",
            int((2 * hit - size).sum()),
        )
        if blend == mix:
            print(
                "selected 4-hop n(including initial), hops, reads, milliseconds p50/p95/max"
            )
            stats[:, 0] += 1
            print(np.quantile(stats[:, [0, 2, 3, 4]], [0.5, 0.95, 1], axis=0))
    with torch.no_grad():
        for subset in np.array_split(final, 128):
            dense = model(subset, 4, model.currents(mix), gain)
            for seed, pred in zip(subset, dense):
                actual = set(
                    i for wave in calibrated.click(int(seed), 4)[0] for i in wave
                )
                assert actual == set(torch.where(pred > 0)[0].tolist())
    print("1024 dense vs sparse checks passed")
    long = audit(calibrated, final[:128], model.f.numpy(), None)
    short = audit(calibrated, final[:128], model.f.numpy(), 4)
    for mode, vals in [("4-hop", short), ("unbounded", long)]:
        size, hit, hops, read, duration = vals.T
        total = int(size.sum())
        print(
            mode,
            "128 seeds, additional selected, teacher-consistent",
            total,
            int(hit.sum()),
            "pure",
            round(float(hit.sum() / max(total, 1)), 4),
            "max nodes inc seed",
            int(size.max() + 1),
            "p95 (ms)",
            round(float(np.quantile(duration, 0.95)), 4),
        )
    calibrated.save(folder / "s10u.npz")
    np.savez(folder / "directions.npz", M=model.B.detach().numpy(), pid=data["pid"])
    # Additional discrete training and evaluation on disjoint prompts.
    new_events = np.random.default_rng(45).choice(
        np.setdiff1d(unused, np.r_[validation, final]), 2048, replace=False
    )
    frozen = model.f.cpu().numpy().copy()
    frozen.setflags(write=False)
    trained = model.compile_graph(mix, gain)
    started = time.perf_counter()
    for seed in new_events:
        trained.observe(int(seed), frozen)
    print(
        "2048 online events seconds",
        round(time.perf_counter() - started, 3),
        "modified Bn, W",
        np.count_nonzero(trained.Bn != calibrated.Bn),
        np.count_nonzero(trained.W != calibrated.W),
    )
    stats = audit(trained, final, frozen, 4)
    size, hit, hops, read, duration = stats.T
    print(
        "after online updates, seed only",
        round(float(np.mean(size == 0)), 4),
        "2+ hops",
        round(float(np.mean(hops >= 2)), 4),
        "TP",
        int(hit.sum()),
        "FP",
        int((size - hit).sum()),
        "TP-FP",
        int((2 * hit - size).sum()),
    )
    print("ms p50 and p95", np.quantile(duration, [0.5, 0.95]))
    trained.save(folder / "s10u_online.npz")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
