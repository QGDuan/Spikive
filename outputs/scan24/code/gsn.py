"""Reference GSN. Scene-specific synapses and a shared one-spike-per-query rule."""

import torch
import torch.nn.functional as F
from torch import nn

from pulse import Network


def sh3(d):
    """Real spherical harmonics, ordering and signs as in the project's CUDA."""
    x, y, z = d.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    return torch.stack(
        (
            0.28209479177387814 * torch.ones_like(x),
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * zz - xx - yy),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (xx - yy),
            -0.5900435899266435 * y * (3 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * zz - xx - yy),
            0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
            -0.4570457994644658 * x * (4 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3 * yy),
        ),
        dim=-1,
    )


def label(sim):
    # Positive affinity, opposite polarity to the FHGS mismatch penalty.
    return torch.sigmoid(100 * (sim.clamp(-1, 1) - 0.85))


def spikes(u, threshold, width=0.10):
    # Hard forward; a logistic surrogate derivative for training.
    p = torch.sigmoid((u - threshold) / width)
    return (u >= threshold).to(u.dtype) + (p - p.detach())


class GSN(nn.Module):
    """Inputs are static observations. Only B (outgoing SH) and V (threshold logit) learn."""

    def __init__(self, xyz, features, src, dst, g, degree=3, decay=0.85):
        super().__init__()
        if degree not in (0, 1, 2, 3) or not 0 <= decay <= 1:
            raise ValueError("invalid SH degree or voltage decay")
        xyz, features, g = [
            torch.as_tensor(x, dtype=torch.float32).detach().clone()
            for x in (xyz, features, g)
        ]
        s, d = [
            torch.as_tensor(x, dtype=torch.int64).detach().clone() for x in (src, dst)
        ]
        n = len(xyz)
        if (
            xyz.shape != (n, 3)
            or features.ndim != 2
            or len(features) != n
            or g.ndim != 1
            or g.shape != s.shape
            or s.shape != d.shape
        ):
            raise ValueError("expected xyz[N,3], features[N,D], src,dst,g[E]")
        if (
            not torch.isfinite(xyz).all()
            or not torch.isfinite(g).all()
            or ((g < 0) | (g > 1) | (s < 0) | (s >= n) | (d < 0) | (d >= n)).any()
        ):
            raise ValueError("invalid coordinates, geometric strength or endpoint")
        valid = features.isfinite().all(1) & (features.norm(dim=1) > 1.0e-8)
        diff = xyz[d] - xyz[s]
        mask = valid[d] & valid[s] & (diff.norm(dim=1) > 1.0e-8) & (g > 0)
        # No dummy semantics for unobserved nodes. An invalid node has no incident synapses.
        self.register_buffer(
            "f", F.normalize(torch.where(valid[:, None], features, 0.0), dim=1)
        )
        self.register_buffer("valid", valid)
        packed = s[mask] * n + d[mask]
        ordered, order = packed.sort()
        if (ordered[1:] == ordered[:-1]).any():
            raise ValueError("merge repeated ordered pairs before training")
        self.register_buffer("s", s[mask][order])
        self.register_buffer("d", d[mask][order])
        self.register_buffer("g", g[mask][order])
        self.register_buffer(
            "basis",
            sh3(F.normalize(diff[mask][order], dim=1))[
                :, : (degree + 1) ** 2
            ].contiguous(),
        )
        self.register_buffer("target", label((self.f[self.s] * self.f[self.d]).sum(1)))
        self.B = nn.Parameter(torch.zeros(n, self.basis.shape[1], device=xyz.device))
        self.V = nn.Parameter(torch.zeros(n, device=xyz.device))
        orders = (
            torch.arange(self.basis.shape[1], device=xyz.device).float().sqrt().floor()
        )
        self.register_buffer("orders", orders)
        self.register_buffer("parity", 1.0 - 2.0 * (orders % 2))
        self.decay = decay

    @property
    def threshold(self):
        return 0.2 + 0.5 * torch.sigmoid(self.V)

    def logits(self, mutual=True):
        source = (self.B[self.s] * self.basis).sum(1)
        if not mutual:
            return source
        # Y_l(-d)=(-1)^l Y_l(d). Same scalar directional function evaluated at the other end.
        reverse = (self.B[self.d] * self.basis * self.parity).sum(1)
        return 0.5 * (source + reverse)

    def currents(self, mix=0.5):
        if not 0 <= mix <= 1:
            raise ValueError("mix must lie in [0,1]")
        learned = torch.tanh(0.5 * self.logits())
        return self.g * ((1 - mix) * (2 * self.target - 1) + mix * learned)

    def forward(self, seeds, hops, current=None, gain=1.0):
        """One independent click per row. Dense training reference for the event decoder."""
        seeds = torch.as_tensor(seeds, dtype=torch.long, device=self.f.device)
        if (
            seeds.ndim != 1
            or (seeds < 0).any()
            or (seeds >= len(self.f)).any()
            or not self.valid[seeds].all()
        ):
            raise ValueError("expected a list of valid seed IDs")
        current = self.currents() if current is None else current
        pulse = F.one_hot(seeds, len(self.f)).float()
        active = pulse
        u = torch.zeros_like(pulse)
        if not gain > 0:
            raise ValueError("gain must be positive")
        threshold = gain * self.threshold
        for _ in range(hops):
            u = (u * self.decay).index_add(1, self.d, pulse[:, self.s] * current)
            touched = (
                torch.zeros_like(u).index_add_(1, self.d, pulse.detach()[:, self.s]) > 0
            )
            pulse = (1 - active) * spikes(u, threshold) * touched
            active = active + pulse
        return active

    def distill(self, steps=50, mask=None, smooth=0.05, power=1.5):
        """Fit each outgoing field on all training pairs or a mask that excludes both directions."""
        if mask is None:
            mask = torch.ones_like(self.g, dtype=torch.bool)
        if not mask.any():
            raise ValueError("no usable training edges")
        opt = torch.optim.Adam([self.B], lr=0.28 if power is not None else 0.24)
        w = self.g[mask] ** power if power is not None else 0.2 + 0.8 * self.g[mask]
        basis, labels, ids = self.basis[mask], self.target[mask], self.s[mask]
        losses = []
        for _ in range(steps):
            z = (self.B[ids] * basis).sum(1)
            edge = (
                F.binary_cross_entropy_with_logits(z, labels, weight=w, reduction="sum")
                / w.sum()
            )
            reg = (
                0.0005 + smooth * self.orders * (self.orders + 1) / 2
            ) * self.B.square()
            loss = edge + reg.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(edge.detach()))
        return losses

    @torch.no_grad()
    def observe_directions(self, edge_ids, lr=0.25):
        """Optional stream update of sender SH on the supplied sample IDs, no dense optimizer slots."""
        ids = torch.as_tensor(edge_ids, dtype=torch.long, device=self.B.device)
        if ids.numel() == 0:
            return
        if ids.ndim != 1 or (ids < 0).any() or (ids >= len(self.s)).any():
            raise ValueError("invalid edge IDs")
        basis = self.basis[ids]
        source = self.s[ids]
        _, rev, count = source.unique(return_inverse=True, return_counts=True)
        err = self.target[ids] - torch.sigmoid((self.B[source] * basis).sum(1))
        delta = (err * self.g[ids] / count[rev])[:, None] * basis
        self.B.index_add_(0, source, lr * delta)

    def tune(self, steps=32, hops=4, batch=12, seed=7, mix=0.5):
        """Surrogate-gradient training of the recurrent dynamics from sampled seed pulses."""
        device = self.f.device
        if not len(self.s):
            raise ValueError("no usable training edges")
        gen = torch.Generator(device=device).manual_seed(seed)
        opt = torch.optim.Adam(
            [{"params": [self.B], "lr": 0.02}, {"params": [self.V], "lr": 0.12}]
        )
        origin = self.B.detach().clone()
        prompts = []
        for _ in range(steps):
            seeds = self.s[
                torch.randint(len(self.s), (batch,), device=device, generator=gen)
            ]
            prompts.append(seeds)
            pred = self(seeds, hops, self.currents(mix))
            with torch.no_grad():
                reachable = F.one_hot(seeds, len(self.f)).float()
                for _ in range(hops):
                    reachable = reachable.index_add(
                        1, self.d, reachable[:, self.s]
                    ).clamp(max=1)
                reachable.scatter_(1, seeds[:, None], 0.0)
                teacher = label(self.f[seeds] @ self.f.T)
            event = (
                reachable * (pred - teacher).square()
            ).sum() / reachable.sum().clamp_min(1)
            loss = (
                event
                + 0.05 * (self.B - origin).square().mean()
                + 0.001 * self.V.square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return torch.cat(prompts).unique() if prompts else self.s[:0]

    @torch.no_grad()
    def compile_graph(self, mix=0.5, gain=1.0):
        """Export only a sparse matrix, a threshold vector, and the global leak factor."""
        if not gain > 0:
            raise ValueError("gain must be positive")
        values = self.currents(mix)
        row = F.pad(torch.bincount(self.s, minlength=len(self.f)).cumsum(0), (1, 0))
        return Network(
            row.int().cpu().numpy().copy(),
            self.d.int().cpu().numpy().copy(),
            values.cpu().numpy().copy(),
            (-gain * self.threshold).cpu().numpy().copy(),
            self.decay,
        )
