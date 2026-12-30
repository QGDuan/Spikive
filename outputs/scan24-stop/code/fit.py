"""Train a scene-specific local decision. No queries, target polygons or view IDs."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from pulse import Network


class Evidence:
    def __init__(self, root, kind):
        self.net = Network.load(Path(root) / f"{kind}_base.npz")
        self.dat = Path(root) / f"{kind}.npz"
        with np.load(self.dat) as z:
            self.ff = z["ff"]
            self.dist = z["dist"]
        self.q = expit(100 * (self.ff - 0.85))
        self.pre = np.repeat(np.arange(len(self.net.Bn)), np.diff(self.net.row))

    def score(self, mode):
        if mode == "feature":
            return self.ff
        if mode == "local":
            # Same length unit in both graphs. 12th geometrical neighbor distance from the xyz cloud.
            r = np.load(self.dat.parent / "radius.npy")
            return np.where(
                self.ff >= 0.85,
                np.sqrt(r[self.pre] * r[self.net.dst]) / np.maximum(self.dist, 1e-8),
                0.0,
            )
        with np.load(self.dat) as z:
            if mode == "views":
                return (z["co"] * z["mu"] + 0.25 * self.q) / (z["co"] + 1)
            if mode == "votes":
                # Exact minimizer of a weighted binary cross-entropy with unit pseudo-count.
                # No observation for background/background. One-sided background = half-weight negative.
                p = z["same"]
                neg = z["other"] + 0.5 * z["amb"]
                return (p + 0.25 * self.q) / (p + neg + 1)
            if mode == "raw":
                p = z["same"]
                neg = z["other"] + 0.5 * z["amb"]
                return p / np.maximum(0.0001, p + neg)
            raise ValueError(mode)


def gates(net, yes):
    # Exact OR in the same pulse engine. Below-threshold weights are zero.
    return replace(net, W=yes.astype("f4"), Bn=np.full_like(net.Bn, -0.5))


@torch.no_grad()
def fit(net, good, learn="BW", steps=32, device="cuda", margin=0.015):
    """Parallel local projection steps. Trainable arrays only W and B.
    Positives must be able to fire individually. Negative excitation is constrained as a group.
    Update biases from both errors. No discrete rollout gradient is needed.
    """

    def tensor(x):
        return torch.tensor(x, device=device)

    i = tensor(net.dst.astype("i8"))
    pos = tensor(good)
    b = tensor(net.Bn)
    w = tensor(net.W)

    def add(x):
        return torch.zeros_like(b).scatter_add_(0, i, x.float())

    npos = add(pos).clamp_min_(1)

    def stats():
        live = (~pos) & (w > 0)
        spill = torch.relu(b + margin + add(live * w))
        missed = torch.relu(margin - (w + b[i])) * pos
        return live, spill, missed

    trace = []
    for step in range(steps + 1):
        live, spill, missed = stats()
        if step in (0, 1, 4, 8, 16, steps):
            trace.append(
                dict(
                    step=step,
                    loss=float(
                        (spill.square() + add(missed.square()) / npos).mean() / 2
                    ),
                    outside=int((spill > 1e-5).sum()),
                    inside=int((missed > 1e-5).sum()),
                )
            )
        if step == steps:
            break
        if "B" in learn:
            b.add_(0.18 * (add(missed) / npos - spill)).clamp_(-0.25, -0.04)
        if "W" in learn:
            w.add_(
                0.78 * (missed - live * (spill / add(live).clamp_min_(1))[i])
            ).clamp_(-1, 1)
    whole = add(live * w) + b
    info = dict(
        trace=trace,
        changed_B=int((b != tensor(net.Bn)).sum()),
        changed_W=int((w != tensor(net.W)).sum()),
        exposed=int((whole >= 0).sum()),
        missed=int(((w + b[i] < 0) & pos).sum()),
        positive=int(pos.sum()),
        max_outside=float(whole.max()),
    )
    return replace(net, W=w.cpu().numpy(), Bn=b.cpu().numpy()), info


def radius(xyz, root):
    from scipy.spatial import cKDTree

    r = cKDTree(xyz).query(xyz, k=[13], workers=6)[0].ravel()
    np.save(Path(root) / "radius.npy", r.astype("f4"))


@torch.no_grad()
def bias_optimal(net, good, device="cuda", margin=0.015):
    """Bias-only ablation without an upper cap on threshold. Bisection on the derivative of the same convex loss."""

    def t(a):
        return torch.tensor(a, device=device)

    w = t(net.W)
    i = t(net.dst.astype("i8"))
    pos = t(good)
    b = t(net.Bn)

    def add(x):
        return torch.zeros_like(b).scatter_add_(0, i, x.float())

    npos = add(pos).clamp_min(1.0)
    risk = add((~pos) * w.clamp_min(0))
    lo = -risk - 1.5
    hi = torch.full_like(lo, -0.0001)
    for _ in range(30):
        v = (lo + hi) / 2
        grad = (v + margin + risk).relu() - add((margin - w - v[i]).relu() * pos) / npos
        lo = torch.where(grad < 0, v, lo)
        hi = torch.where(grad > 0, v, hi)
    b = torch.minimum(hi, torch.maximum(b, lo))
    return replace(net, Bn=b.cpu().numpy()), dict(
        exposed=int((risk + b >= 0).sum()), missed=int(((w + b[i] < 0) & pos).sum())
    )
