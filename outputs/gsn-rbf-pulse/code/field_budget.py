"""Receiver budget at fixed source IDs, frozen features and fixed teacher.

Run from the same environment as joint_rbf.py. No image masks, click seeds,
held-out view annotations, segmentation scores or test-derived fitting weights.
As in joint_rbf.py, the test is recovery of teacher decisions on unseen
receiver IDs, not an independent semantic test or a multi-hop click benchmark.
"""
import csv
import time
from collections import defaultdict

import numpy as np
import torch

from field_rbf import (
    Context, OLD, OUT, SCENES, envelope, index, kernel, predict, radius,
    sh, teacher, unit,
)
from joint_rbf import ridge

SOURCES, SOURCE_SEED, EXTRA_SEED = 4096, 421, 409
BASE = 8192
BUDGETS = (2048, BASE, 16384, 32768)
UPPER_SMALL = (2 * BASE) // 100
STEPS = (10, 100, 500)


def samples(n):
    """Nested training prefixes; restore the original sorted order at each fit."""
    ran = np.random.default_rng
    ids = np.arange(n)
    src = np.sort(ran(SOURCE_SEED).choice(n, SOURCES, replace=False))
    base = ran(97).choice(n, BASE, replace=False)
    pool = np.setdiff1d(ids, base)
    val = np.sort(ran(79).choice(pool, BASE, replace=False))
    pool = np.setdiff1d(pool, val)
    test = np.sort(ran(392).choice(pool, BASE, replace=False))
    pool = np.setdiff1d(pool, test)
    extra = ran(EXTRA_SEED).choice(pool, max(BUDGETS)-BASE, replace=False)
    train = np.concatenate((base, extra))
    assert len(np.unique(np.r_[train, val, test])) == max(BUDGETS) + 2 * BASE
    return src, {b: np.sort(train[:b]) for b in BUDGETS}, test


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def chunks(src, receivers):
    bs = min(256, (1 << 21) // len(receivers))
    return src.split(bs)


def design(x, src, j, tables):
    y = teacher(tables, src, j)
    v = x[j][None] - x[src, None]
    d = v.norm(dim=2)
    r = radius(d, y)
    u = d / r
    g = kernel(u) * (envelope(u) * (d > 1.e-8))[:, :, None]
    D = g[:, :, :, None] * sh(unit(v), 2)[:, :, None, :]
    return D, y, r


def train(x, src, j, tables):
    fits, positive, scale = [], [], []
    for s in chunks(src, j):
        D, y, r = design(x, s, j, tables)
        fits.append(ridge(D, y, 2))
        positive.append(y.sum(1))
        scale.append(r)
        del D
    c = torch.cat(fits)
    if not torch.isfinite(c.half()).all():
        raise ArithmeticError('Non-finite SH coefficients')
    return c, torch.cat(scale), torch.cat(positive).cpu().numpy()


def score(x, src, j, tables, c, r):
    """Per-source y, tp, union, and prediction count, matching joint_rbf.py."""
    values = []
    c = c.half().float()
    for start in range(0, len(src), 256):
        sl = slice(start, start + 256)
        s = src[sl]
        y = teacher(tables, s, j)
        v = x[j][None] - x[s, None]
        d = v.norm(dim=2)
        u = d / r[sl]
        env = envelope(u) * (d > 1.e-8)
        a = predict(c[sl], sh(unit(v), 2), kernel(u), env) >= .5
        values.append(torch.stack((y.sum(1), (a & y).sum(1), (a | y).sum(1), a.sum(1)), 1))
    return torch.cat(values).cpu().numpy()


def normal_system(x, src, j, tables):
    # Match joint_rbf.ridge exactly, keeping H and b for the fixed-design GD check.
    hessian, rhs = [], []
    for s in chunks(src, j):
        D, y, _ = design(x, s, j, tables)
        X = D.flatten(2)
        A = X.transpose(1, 2)
        H = A @ X
        diag = H.diagonal(dim1=1, dim2=2)
        power = diag.reshape(len(s), 5, 9).mean(dim=2)
        ell = torch.arange(9, device=x.device).sqrt().floor()
        lam = .0005 + power[:, :, None] * (.001 + .0015 * ell * (ell + 1))
        diag.add_(lam.flatten(1))
        hessian.append(H)
        rhs.append(A @ y.float()[:, :, None])
        del D, X, A
    return torch.cat(hessian), torch.cat(rhs)


def optimize(x, src, j, tables, direct):
    H, b = normal_system(x, src, j, tables)
    # One safe step per source for .5 c^T H c - b^T c. ||H||_inf >= lambda_max(H).
    rate = H.abs().sum(2).amax(1)[:, None, None].reciprocal()
    opt = direct.reshape(-1, 45, 1)
    residual = (H @ opt - b).norm() / b.norm()
    if not residual < 1.e-4:
        raise ArithmeticError('Inconsistent normal system')
    c = torch.zeros_like(opt)

    def gap(z):
        d = (z - opt).double()
        return (d * (H.double() @ d)).sum((1, 2)).cpu().numpy()

    initial = gap(c)
    out = {}
    previous, elapsed = 0, 0.
    for t in STEPS:
        t0 = clock()
        for _ in range(t - previous):
            c.addcmul_(rate, b - H @ c)
        elapsed += clock() - t0
        previous = t
        out[t] = (c.view(-1, 5, 9).clone(), gap(c), elapsed)
    return initial, out, residual.item()


def ratio(a, b):
    return a / b if b else ''


def summarize(scene, label, train_n, v, base_pos, positive):
    y, tp, un, pred = v.T
    pos = y > 0
    valid = un > 0
    f = np.divide(tp, un, out=np.zeros(len(un)), where=valid)
    return dict(scene=scene, support=label, train=train_n, sources=len(v),
                calibrated=BASE, test=BASE, ref_train_positive=base_pos.sum(),
                train_positive=positive.sum(), supported_3=int((positive >= 3).sum()),
                teacher_hits=y.sum(), predicted=pred.sum(), tp=tp.sum(), union=un.sum(),
                micro_iou=ratio(tp.sum(), un.sum()),
                macro_iou=ratio(f[pos].sum(), pos.sum()), macro_n=pos.sum(),
                macro_any_union=ratio(f[valid].sum(), valid.sum()), union_n=valid.sum(),
                precision=ratio(tp.sum(), pred.sum()), recall=ratio(tp.sum(), y.sum()))


def groups(base):
    return dict(all=np.ones(len(base), dtype=bool), small=(base > 0) & (base <= UPPER_SMALL),
                large=base > UPPER_SMALL, unsupported=base == 0, tiny=(base > 0) & (base <= 16))


def write(suffix, rows):
    with (OUT/'metrics'/('field_budget'+suffix+'.csv')).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def experiment():
    print('GPU', torch.cuda.get_device_name(), flush=True)
    results, times, step_results = [], [], []
    pooled, step_pool = defaultdict(list), defaultdict(list)
    for sc in SCENES:
        scene_begin = clock()
        C = Context(sc)
        x = torch.as_tensor(np.load(OLD/'models'/f'{sc}.npz')['xyz'], device='cuda')
        src, train_sets, test = samples(C.n)
        with np.load(OUT/'models'/f'{sc}_field.npz') as m:
            base_pos = m['p'][src].reshape(-1).astype('i8')
            base_r, base_c = m['r'][src], m['c'][src]
        base_test = np.load(OUT/'metrics'/f'{sc}_test.npy')[src, :4]
        s = torch.as_tensor(src, device='cuda')
        q = torch.as_tensor(test, device='cuda')
        test_tables = list(index(C, test))
        if sc == SCENES[0]:
            # Warm up CUDA kernels and solver without touching held-out receivers.
            warm = train_sets[2048]
            train(x, s[:64], torch.as_tensor(warm, device='cuda'), list(index(C, warm)))
        for budget in BUDGETS:
            torch.cuda.reset_peak_memory_stats()
            t0 = clock()
            j = torch.as_tensor(train_sets[budget], device='cuda')
            tables = list(index(C, train_sets[budget]))
            t1 = clock()
            c, r, p = train(x, s, j, tables)
            t2 = clock()
            value = score(x, s, q, test_tables, c, r)
            t3 = clock()
            assert np.array_equal(value[:, 0], base_test[:, 0]), (sc, budget, 'different teacher')
            stats = dict(scene=sc, train=budget, sources=len(src),
                         batch=min(256, (1 << 21) // budget),
                         index_s=t1-t0, fit_s=t2-t1, score_s=t3-t2,
                         peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                         c_max_diff='', test_rows_differ='', relative_normal_residual='')
            if budget == BASE:
                assert np.array_equal(base_pos, p) and np.array_equal(base_r, r.cpu().numpy())
                stats['c_max_diff'] = abs(c.half().cpu().numpy().astype('f4')-base_c).max()
                stats['test_rows_differ'] = int(np.any(value != base_test, axis=1).sum())
                initial, variants, residual = optimize(x, s, j, tables, c)
                stats['relative_normal_residual'] = residual
                cases = [(t, score(x, s, q, test_tables, cc, r), g, elapsed)
                         for t,(cc,g,elapsed) in variants.items()]
                cases.append(('direct', value, np.zeros_like(initial), ''))
                for t, v, gap, elapsed in cases:
                    row = summarize(sc, 'all', budget, v, base_pos, p)
                    row.update(steps=t, relative_gap=ratio(gap.sum(), initial.sum()), update_only_s=elapsed)
                    step_results.append(row)
                    step_pool[t].append((v, base_pos, p, gap, initial, elapsed))
                del variants
            times.append(stats)
            for label, keep in groups(base_pos).items():
                triple = value[keep], base_pos[keep], p[keep]
                row = summarize(sc, label, budget, *triple)
                results.append(row)
                pooled[label, budget].append(triple)
            del tables
        del test_tables
        print(sc, 'seconds', round(clock()-scene_begin, 2),
              'micro', [round(z['micro_iou'], 4) for z in results if z['scene']==sc and z['support']=='all'],
              'baseline mismatches', times[-3]['test_rows_differ'], flush=True)
    for (label, budget), arrays in pooled.items():
        total = [np.concatenate(a) for a in zip(*arrays)]
        results.append(summarize('all', label, budget, *total))
    for t, arrays in step_pool.items():
        values, base_p, p, gap, initial = (np.concatenate(a) for a in list(zip(*arrays))[:5])
        row = summarize('all', 'all', BASE, values, base_p, p)
        elapsed = '' if t=='direct' else sum(v[-1] for v in arrays)
        row.update(steps=t, relative_gap=ratio(gap.sum(), initial.sum()), update_only_s=elapsed)
        step_results.append(row)
    write('', results)
    write('_timing', times)
    write('_steps', step_results)


if __name__ == '__main__':
    experiment()
