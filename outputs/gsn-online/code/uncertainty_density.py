"""V5 density hook for FHGS surfels. Read-only training-view observations.

Each local sample j has soft teacher agreement p[v,j] with the frozen parent.
Use the Brier reduction Var_j(E_v p[v,j]) for location-conditioned prediction,
with the diagonal view pairs removed to avoid promoting unrepeatable texture.
The maintained statistic is O(1) per point independent of the camera count.
Only the geometric candidate buffer is re-ranked; children still come from
the original GaussianModel clone/split routines with exact feature inheritance.
"""
import csv
import torch
from semantic_density import SemanticDensity, _keys


def _axes(g):
    """The two columns of R(q) diag(s) used in FHGS densify_and_split."""
    a, x, y, z = g.get_rotation.unbind(1)
    s = g.get_scaling
    dx = torch.stack((1-2*(y*y+z*z), 2*(x*y+a*z), 2*(x*z-a*y)), 1)
    dy = torch.stack((2*(x*y-a*z), 1-2*(x*x+z*z), 2*(y*z+a*x)), 1)
    return dx*s[:, :1], dy*s[:, 1:2]


class UncertaintyDensity(SemanticDensity):
    temperature = 0.2

    @torch.no_grad()
    def accumulate(self, p, w):
        """p is [5, n] and w is [n]. No camera may be added twice per interval."""
        if self.mass is None:
            self.mass = torch.zeros_like(w)
            self.views = torch.zeros_like(w)
            self.mass2 = torch.zeros_like(w)
            self.local = torch.zeros_like(p)
            self.diagonal = torch.zeros_like(w)
            self.second = torch.zeros_like(w)
        self.mass += w
        self.views += w > 0
        self.mass2 += w.square()
        self.local += p*w
        self.diagonal += w.square()*p.var(dim=0, correction=0)
        self.second += w*p.square().mean(0)

    def uncertainty(self):
        m = self.mass.clamp_min(1.e-8)
        mean = self.local/m
        # Within each Gaussian, spatial variation vs camera disagreement.
        spatial = 4*mean.var(dim=0, correction=0)
        disagreement = 4*(self.second/m - mean.square().mean(0)).clamp(0., .25)
        # Numerator = sum_{v!=u} w_v w_u Cov_j(p_vj, p_uj).
        # Normalize by m^2 + m, equivalent to shrinking the pairwise estimate
        # for low support. A singleton or a polarity reversal has zero bonus.
        excess = (spatial*m.square()-4*self.diagonal).clamp_min(0.)
        gain = torch.where(self.views >= 2, excess/(m*(m+1)), 0.)
        edge = (gain / (1+disagreement)).clamp(0., 1.)
        pairs = (m.square()-self.mass2).clamp_min(0.)
        return edge, spatial, disagreement, pairs

    @torch.no_grad()
    def observe(self, g, pkg, cam, t):
        self.iteration = t
        cfg = self.schedule
        if t >= cfg.densify_until_iter or t <= cfg.densify_from_iter or t % self.stride:
            return
        if cam.image_name in self.used:
            return
        self.used.add(cam.image_name)
        X = g.get_xyz.detach()
        P = cam.full_proj_transform
        A = P[:3, (0,1,3)]
        C = X@A + P[3, (0,1,3)]
        dx, dy = _axes(g)
        L, H = dx@A, dy@A
        W, h = int(cam.image_width), int(cam.image_height)
        teacher = pkg['semantic'].flatten(1).T
        feature = g.get_semantic
        norm = feature.norm(dim=1)
        ok = pkg['visibility_filter'].flatten() & (norm > 1.e-6)
        depth = pkg['surf_depth'].flatten()
        ps = []
        for j, loc in enumerate((C, C-L, C+L, C-H, C+H)):
            z = loc[:, 2]
            safe = z.clamp_min(.001)
            u = ((loc[:, 0]/safe+1)*(.5*W)).floor().long()
            v = ((loc[:, 1]/safe+1)*(.5*h)).floor().long()
            ok &= (z > .01) & (u >= 0) & (v >= 0) & (u < W) & (v < h)
            idx = v.clamp(0,h-1)*W+u.clamp(0,W-1)
            d = depth[idx]
            if j == 0:
                alpha = pkg['rend_alpha'].flatten()[idx]
                rel = (d-z).abs()/safe
                ok &= (alpha > .1) & (rel < .10)
                weight = alpha*(1-10*rel)
            else:
                # A nearer occluder is not an observation of the parent.
                # A farther surface can be a genuine silhouette.
                ok &= (d<=0) | (d>=.9*z)
            f = teacher[idx]
            r = f.norm(dim=1)
            ok &= (r > 1.e-6) & torch.isfinite(r)
            cos = (feature*f).sum(1)/(norm*r).clamp_min(1.e-12)
            ps.append(((cos.clamp(-1.,1.)-1.)/self.temperature).exp())
        self.accumulate(torch.nan_to_num(torch.stack(ps)), torch.where(ok, weight, 0.))

    def clear(self):
        super().clear()
        self.local = self.diagonal = self.second = self.mass2 = None

    @torch.no_grad()
    def allocate(self, g, threshold, extent):
        f = g.get_semantic
        if f.requires_grad:
            raise RuntimeError('unfrozen feature')
        n = len(f)
        if self.mass is None or n != len(self.mass) or n == 0:
            self.clear()
            return
        scalar = g.xyz_gradient_accum.flatten()/g.denom.flatten().clamp_min(1)
        fixed = scalar >= threshold
        edge, spatial, conflict, pairs = self.uncertainty()
        sizes = g.get_scaling
        major = sizes.max(dim=1).values
        clone = major <= g.percent_dense*extent
        ratio = major/sizes.min(dim=1).values.clamp_min(1.e-10)
        keys = _keys(f) if self.fast else f
        _, group, count = torch.unique(keys, return_inverse=True, return_counts=True,
                                       dim=None if self.fast else 0)
        # Keep V4's repeated-thin-family penalty and coefficient for comparison.
        pressure = ((count[group].float()/max(64,.005*n)-1)/3).clamp(0.,1.)
        thin = ((ratio-16)/48).clamp(0.,1.)
        risk = thin*pressure*(1-edge)
        score = scalar*(1+.80*edge)*(1-.96*risk)
        # Keep separate clone / split budgets so boundary proposals cannot
        # spend the geometric budget for already small Gaussians on large ones.
        selected = torch.zeros_like(fixed)
        clone_cap, split_cap = torch.stack(((fixed & clone).sum(),(fixed & ~clone).sum())).tolist()
        for kind, cap in ((clone, clone_cap), (~clone, split_cap)):
            if cap:
                ranked = score.masked_fill(~kind, -torch.inf)
                chosen = torch.topk(ranked, cap, sorted=False).indices
                selected[chosen] = ranked[chosen] >= threshold
        add, drop = selected & ~fixed, fixed & ~selected
        supported = self.views >= 2
        names = ('selected promoted demoted supported contrast thin_large old_thin new_thin '
                 'clones splits promoted_clones promoted_splits max_family').split()
        values = torch.stack([selected.sum(), add.sum(), drop.sum(), supported.sum(),
                (edge>0).sum(), (risk>.5).sum(), (fixed & (risk>.5)).sum(),
                (selected & (risk>.5)).sum(), (selected & clone).sum(), (selected & ~clone).sum(),
                (add & clone).sum(), (add & ~clone).sum(), count.max()]).tolist()
        rec = dict(iteration=self.iteration, points=n, cameras=len(self.used),
                   threshold=float(threshold), budget=clone_cap+split_cap,
                   clone_cap=clone_cap, split_cap=split_cap, unique_semantic=len(count))
        rec.update(zip(names, values))
        def avg(x, mask):
            return (x*mask).sum()/mask.sum().clamp_min(1)
        rec.update(zip(('spatial_uncertainty','view_disagreement','pair_mass','priority_accepted',
                        'priority_original','priority_promoted','priority_demoted'),
                       torch.stack([avg(spatial,supported), avg(conflict,supported),
                                    avg(pairs,supported), avg(edge,selected), avg(edge,fixed),
                                    avg(edge,add), avg(edge,drop)]).tolist()))
        self.rows.append(rec)
        if self.path:
            with self.path.open('w' if len(self.rows)==1 else 'a', newline='') as out:
                writer = csv.DictWriter(out, list(rec))
                if len(self.rows)==1:
                    writer.writeheader()
                writer.writerow(rec)
        g.xyz_gradient_accum[drop] = 0.
        g.xyz_gradient_accum[add] = (1.25*threshold)*g.denom[add]
        self.clear()

    def summary(self):
        out = super().summary()
        out['method'] = 'tangent_brier_crossview'
        out['temperature'] = self.temperature
        for key in ('splits','promoted_clones','promoted_splits','clone_cap','split_cap'):
            out[key] = sum(row[key] for row in self.rows)
        return out


def install(trainer, log_path=None, stride=5):
    if hasattr(trainer, 'semantic_density'):
        raise ValueError('already installed')
    if stride <= 0:
        raise ValueError('positive stride required')
    ctl = UncertaintyDensity(trainer, log_path, stride)
    g = trainer.gaussians
    old_loss = trainer.loss_computer
    old_densify = g.densify_and_prune
    def observe(pkg, cam, i):
        ctl.observe(g, pkg, cam, i)
        return old_loss(pkg, cam, i)
    def select(max_grad, min_opacity, extent, max_screen_size):
        ctl.allocate(g, max_grad, extent)
        return old_densify(max_grad, min_opacity, extent, max_screen_size)
    trainer.loss_computer = observe
    g.densify_and_prune = select
    trainer.semantic_density = ctl
    return ctl
