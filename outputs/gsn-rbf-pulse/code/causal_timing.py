"""Post-hoc intervention on the pilot horse plaque failure, never for training.

Run with the same environment and paths as score_rbf.py. Uses the independent
fit (*_split), not the later joint fit. In-memory 12-bit code swaps hold graph
topology, every other current, seed and rendering parameters fixed. This is a
mechanism check for one failure, not an estimate of generalization.
"""
import argparse
import numpy as np
import torch
from score_rbf import (OUT, OLD, METRICS, RUN, Renderer, cases, entries, getimage,
                       save, score, setup_device)
from field_rbf import kernel, envelope, sh, unit
from rbf_engine import Packed
from fit import Evidence
from ablate import adapt
from context import Context

EDGES = {"e1": (37635, 5529), "e2": (10075, 16469)}
SCENE = "horse"
SEED = 1966


def index(net, i, j):
    e = np.arange(net.row[i], net.row[i+1])
    hit, = e[net.edge[e] >> 12 == j]
    return int(hit)


def explain(path, old, direct):
    state = np.load(OUT / "models/horse_split.npz")
    val = np.load(METRICS / "horse_split.npy").astype("f4")
    xyz = torch.from_numpy(np.load(OLD / "models/horse.npz")["xyz"])
    ev = Evidence(path / "data", "ray")
    p = ev.score("votes")
    theta = adapt(ev, p)
    context = Context(SCENE)
    for name, (i, j) in EDGES.items():
        pos, = np.flatnonzero((ev.pre == i) & (ev.net.dst == j))
        v = xyz[j] - xyz[i]
        d = v.norm() / float(state["r"][i, 0])
        c = torch.from_numpy(state["c"][i]).float()
        h = float(((sh(unit(v), 2) @ c.T * kernel(d)).sum() * envelope(d)).clamp(0, 1))
        trust = float(val[i, 1] / (val[i, 2] + 2.0))
        before = float(p[pos])
        after = before + .12 * trust * (h - .6)
        orig = int(old.edge[index(old, i, j)]) & 4095
        modified = int(direct.edge[index(direct, i, j)]) & 4095
        expect = round(4095 * (.375 + .625 * (before - .55)) / float(theta[j]))
        assert .55 <= before < .75 <= after and orig == expect and modified == 4095
        def q(a, b):
            yes, total, _ = context.votes(a)
            return yes[b] / max(total[b], 1)
        yield dict(edge=name, sender=i, receiver=j, p=before, trust=trust,
                   field=h, modified_p=after, old_code=orig, direct_code=modified,
                   q=q(i, j), q_reverse=q(j, i))


def interventions(nets):
    for tag, net in nets.items():
        other = nets["direct" if tag == "oldpack" else "oldpack"]
        for subset in ((), ("e1",), ("e2",), ("e1", "e2")):
            saved = {}
            try:
                for key in subset:
                    edge = EDGES[key]
                    e = index(net, *edge)
                    saved[e] = net.edge[e]
                    net.edge[e] = other.edge[index(other, *edge)]
                ids, ends, _ = net.click(SEED)
                ticks = np.full(net.n, -1, "i4")
                ticks[ids] = np.repeat(np.arange(len(ends)), np.diff(np.r_[0, ends]))
                meta = dict(base=tag, swapped="+".join(subset) or "none",
                            donor="none" if not subset else ("direct" if tag == "oldpack" else "oldpack"),
                            n=len(ids), waves=len(ends), t37635=ticks[37635], t5529=ticks[5529],
                            t10075=ticks[10075], t16469=ticks[16469],
                            cofire=ticks[5529] == ticks[10075] >= 0)
                yield meta, ids, ticks
            finally:
                for edge, code in saved.items():
                    net.edge[edge] = code


@torch.no_grad()
def main(args):
    driver = setup_device()
    path = RUN / "scenes" / SCENE
    z, = [q for q in cases(True) if q["scene"] == SCENE and q["seed"] == SEED and q["click"] == 0]
    gt = list(entries(path))[z["idx"]][1]
    assert int(np.load(path / f"obs/pick{z['src']}.npz")["ids"][z["y"], z["x"]]) == SEED
    nets = {tag: Packed(OUT / f"models/horse_{tag}.bin") for tag in ("oldpack", "direct", "weak")}
    evidence = list(explain(path, nets["oldpack"], nets["direct"]))
    save(METRICS / "baseline_check_causal_edges.csv", evidence)
    renderer = Renderer(path)
    images = dict(gt=gt, rgb=getimage(path, z["src"]), xy=[z["x"], z["y"]])
    rows = []
    for meta, ids, ticks in interventions(nets):
        tag = f"{meta['base']}_{meta['swapped']}"
        if tag == "oldpack_none":
            reference = ticks
        new = np.flatnonzero((reference < 0) & (ticks >= 0))
        t0 = int(ticks[new].min()) if new.size else -1
        h = renderer.mask(z["src"], ids)
        info = dict(**z, **meta, first_new_tick=t0,
                    first_new_ids=" ".join(map(str, new[ticks[new] == t0])), **score(h, gt))
        rows.append(info)
        images[tag] = h
        print(tag, meta["n"], meta["t5529"], meta["t10075"], round(info["iou"], 6))
    if args.save:
        np.savez_compressed(RUN / "rbf/evaluation/horse_interventions.npz", **images)
    save(METRICS / "baseline_check_causal.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Save lossless RGB and all 12 trial masks")
    main(parser.parse_args())
