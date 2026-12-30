"""Reallocate field observations only when the original teacher support is <17.

Frozen source geometry and sparse candidate pairs. Like profiles.py, compile
the sparse 'solid' rule via exact pair packing. The third receiver split
audits one-hop agreement only, after both graphs have already been written.
"""
import csv
import filecmp
import numpy as np
import torch

from profiles import Profiles, CACHE, pack
from field_budget import samples, clock, chunks, BASE
from joint_rbf import ridge
from field_rbf import (SCENES, OLD, OUT, Context, index, teacher, sh, unit,
                       predict, radius, kernel, envelope)

WORK = CACHE/'adaptive'
LIMIT = 17
TRAIN = 32768


def cuda(a):
    return torch.as_tensor(a, device='cuda')


def impossible(C):
    # For every possible j: positive_ij <= sum_v quality_iv * confidence_iv.
    # If even this bound is too low the target vector is identically zero,
    # hence ridge gives zero coefficients and both calibration scores are 0.
    bound = np.zeros(C.n, 'i4')
    for q, code, _, loc, conf in C.tables:
        bound += q[code[loc]].astype('i4') * conf
    return bound < 13770


def fit_rows(C, x, S, receivers):
    tables = list(index(C, receivers))
    J = cuda(receivers)
    out = []
    for s in chunks(S, J):
        y = teacher(tables, s, J)
        v = x[J][None] - x[s, None]
        d = v.norm(dim=2)
        r = radius(d, y)
        u = d/r
        g = kernel(u)*(envelope(u)*(d > 1.e-8))[:, :, None]
        D = g[:, :, :, None] * sh(unit(v), 2)[:, :, None, :]
        c = ridge(D, y, 2)
        a = ridge(g[:, :, :, None], y, 0).squeeze(2)
        out.append((r, y.sum(1), c.half(), a.half()))
        del D
    r, p, c, a = (torch.cat(t) for t in zip(*out))
    assert torch.isfinite(c).all() and torch.isfinite(a).all()
    return r, p, c.float(), a.float()


def verify(C, x, S, receivers, r, c, a):
    tables = list(index(C, receivers))
    J = cuda(receivers)
    out = []
    for i in range(0, len(S), 256):
        sl = slice(i, i + 256)
        s = S[sl]
        y = teacher(tables, s, J)
        v = x[J][None] - x[s, None]
        d = v.norm(dim=2)
        u = d/r[sl]
        g = kernel(u)
        env = envelope(u)*(d > 1.e-8)
        stats = [y.sum(1)]
        for score in (predict(c[sl], sh(unit(v), 2), g, env), (g*a[sl, None, :]).sum(2)*env):
            hit = score >= .50
            stats.extend([(y & hit).sum(1), (y | hit).sum(1), hit.sum(1)])
        out.append(torch.stack(stats, 1))
    return torch.cat(out).cpu().numpy().astype('u2')


def patch_fields(z, x, ids, r, c, a):
    """Compute h_ij and h_ji only when the emitting endpoint was re-fitted."""
    remap = np.full(z.n, -1, 'i4')
    remap[ids] = np.arange(len(ids))
    def one_side(src, dst):
        ix = np.flatnonzero(remap[src] >= 0)
        values = []
        for start in range(0, len(ix), 131072):
            sel = ix[start:start+131072]
            source, target = src[sel], dst[sel]
            row = cuda(remap[source])
            v = x[cuda(target)]-x[cuda(source)]
            Y = sh(unit(v), 2)
            u = v.norm(dim=1)/r[row, 0]
            g, e = kernel(u), envelope(u)
            h = (((Y[:, None, :]*c[row]).sum(-1)*g).sum(1)*e).clamp(0, 1)
            f = (a[row]*g).sum(1)*e
            values.append(torch.stack((h, f), dim=1))
        return ix, torch.cat(values).cpu().numpy()
    return one_side(z.src, z.dst), one_side(z.dst, z.src)


def record(ys, prefix):
    v = ys.astype('i8')
    tp, un = v[:, 1:3].sum(0)
    rows = v[:, 0] > 0
    return {prefix+'_tp': tp, prefix+'_union': un,
            prefix+'_micro': tp/un if un else '',
            prefix+'_macro': np.mean(v[rows,1] / v[rows,2]) if rows.any() else ''}


def profile(z):
    extra = z.links(.70, .75)
    return extra, np.where(extra, .54, z.local_w())


@torch.no_grad()
def run(sc):
    t0 = clock()
    torch.cuda.reset_peak_memory_stats()
    z = Profiles(sc)
    old_extra, old_w = profile(z)
    path = WORK/f'{sc}_control.bin'
    old_count = pack(path, z.n, z.src, z.dst, old_w, exact=True)
    if not filecmp.cmp(path, OUT/'models'/f'{sc}_rbf.bin', shallow=False):
        raise ValueError(f'{sc}: original control differs')
    x = cuda(np.load(OLD/'models'/f'{sc}.npz')['xyz'])
    C = Context(sc)
    old_cal = np.load(OUT/'metrics'/f'{sc}_holdout.npy')
    with np.load(OUT/'models'/f'{sc}_field.npz') as m:
        base = m['p'].astype('i4')
        low = base < LIMIT
        skip = low & impossible(C)
        assert not np.any(base[skip]) and not np.any(old_cal[skip])
        assert not np.any(m['c'][skip]) and not np.any(m['iso'][skip])
    ids = np.flatnonzero(low & ~skip)
    S = cuda(ids)
    _, train_sets, test = samples(C.n)
    pool = np.setdiff1d(np.arange(C.n), train_sets[BASE])
    cal = np.sort(np.random.default_rng(79).choice(pool, BASE, replace=False))
    assert not np.intersect1d(train_sets[TRAIN], np.r_[cal,test]).size
    t1 = clock()
    r,p,c,a = fit_rows(C,x,S,train_sets[TRAIN])
    support = p.cpu().numpy()
    assert np.all(support >= base[ids])
    t2 = clock()
    scores = verify(C,x,S,cal,r,c,a)
    assert np.array_equal(scores[:,0], old_cal[ids,0])
    t3 = clock()
    (fwd,h), (bwd,hr) = patch_fields(z,x,ids,r,c,a)
    t4 = clock()
    edges = []
    for tag, col, j in [('adapt',0,1),('adaptIso',1,4)]:
        tau = scores[:,j].astype('f4')/(scores[:,j+1].astype('f4')+2)
        z.trust[ids] = tau
        z.tau[fwd] = z.trust[z.src[fwd]]
        z.rev[bwd] = z.trust[z.dst[bwd]]
        z.h[fwd] = h[:, col]
        z.hr[bwd] = hr[:, col]
        extra, w = profile(z)
        # Check the pre-encoding logic, as changing the input order/rank
        # at a receiver can change packed numbers for other incoming edges.
        changed = w != old_w
        assert not np.any(changed & ~low[z.src] & ~low[z.dst])
        assert np.array_equal(w >= 1, old_w >= 1)
        count = z.write(tag, w)
        edges.append(dict(scene=sc, method=tag, n=z.n, control_byte_equal=1,
                          baseline_edges=old_count, edges=count, altered_weights=changed.sum(),
                          weak_local_changed=(changed & (z.local >= 0)).sum(),
                          baseline_bridges=old_extra.sum(), bridges=extra.sum(),
                          added=(extra & ~old_extra).sum(), removed=(old_extra & ~extra).sum()))
    t5 = clock()
    # Keep only sparse replacement rows in scratch for independent inspection.
    np.savez(WORK/f'{sc}_patch.npz', ids=ids, p=support, r=r.cpu().numpy(),
             c=c.half().cpu().numpy(),iso=a.half().cpu().numpy(),holdout=scores)
    old_test = np.load(OUT/'metrics'/f'{sc}_test.npy')
    new_test = verify(C,x,S,test,r,c,a)
    assert not np.any(old_test[skip]) and np.array_equal(old_test[ids,0], new_test[:,0])
    np.save(WORK/f'{sc}_test.npy', new_test)
    t6 = clock()
    timing = dict(scene=sc, n=z.n, threshold_exclusive=LIMIT, original_train=BASE,
                  expanded_train=TRAIN, eligible=low.sum(), proven_zero=skip.sum(), refitted=len(ids),
                  refitted_without_base_positive=(base[ids]==0).sum(),
                  valid_radius_before=(base[ids]>=3).sum(), valid_radius_after=(support>=3).sum(),
                  forward_edges=len(fwd), reverse_edges=len(bwd), prepare_s=t1-t0,
                  fit_s=t2-t1, calibration_s=t3-t2, rescore_s=t4-t3,
                  pack_both_s=t5-t4, audit_and_save_s=t6-t5, total_s=t6-t0,
                  peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    return timing, edges, (base[ids], old_test[ids,:3], new_test[:, :3],
                           new_test[:, [0,4,5]])


def summarize(sc, arrays):
    p, old, new, iso = arrays
    for name, keep in [('refitted',p<LIMIT),('tiny',p>0),('zero',p==0)]:
        yield dict(scene=sc, support=name, sources=int(keep.sum()),
                   teacher_positive_sources=int((old[keep,0]>0).sum()),
                   teacher_hits=old[keep,0].sum(), **record(old[keep], 'rbf'),
                   **record(new[keep], 'adapt'), **record(iso[keep], 'adaptIso'))


def save(name, rows):
    with (OUT/'metrics'/f'adaptive_{name}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    WORK.mkdir(parents=True, exist_ok=True)
    times, links, scores, arrays = [], [], [], []
    for scene in SCENES:
        timing, edges, result = run(scene)
        times.append(timing)
        links.extend(edges)
        arrays.append(result)
        scores.extend(summarize(scene, result))
        print(scene, timing['refitted'], round(timing['total_s'],2), edges[0], flush=True)
    scores.extend(summarize('all', [np.concatenate(t) for t in zip(*arrays)]))
    save('field',times)
    save('links',links)
    save('test',scores)
