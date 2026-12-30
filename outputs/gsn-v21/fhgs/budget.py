"""One-sided per-UID optical constraints. No reference images or masks."""
import torch

class FamilyBudget:
    @torch.no_grad()
    def __init__(self,model):
        self.alpha=model.get_opacity[:,0].detach().clone()
        self.log_area=model._scaling.sum(1).detach().clone()
        assert (self.alpha>0).all() and self.log_area.isfinite().all()

    def grouped(self,m,uid,p):
        peak=torch.zeros_like(self.alpha).scatter_add_(0,uid,p)
        area_ratio=(m._scaling.sum(1)-self.log_area[uid]).exp()
        integrated=torch.zeros_like(peak).scatter_add_(0,uid,p*area_ratio)
        return peak,integrated

    @torch.no_grad()
    def project(self,m,uid,audit=False):
        p=m.get_opacity[:,0]
        peak,mass=self.grouped(m,uid,p)
        # Largest feasible common coefficient preserves the ratio of sibling opacities.
        tiny=torch.finfo(p.dtype).tiny
        gain=(self.alpha/torch.maximum(peak,mass).clamp_min(tiny)).clamp_max_(1.)
        scale=gain[uid]
        q=(p*scale).clamp(tiny,1.-torch.finfo(p.dtype).eps)
        logit=m._opacity[:,0]
        logit.copy_(torch.where(scale<1.,q.logit(),logit))
        if audit:
            a,b=self.grouped(m,uid,m.get_opacity[:,0])
            ratio=torch.maximum(a,b)/self.alpha
            assert torch.isfinite(ratio).all() and (ratio.max()<1.0001)
            return dict(active=int((gain<1).sum()),area_limited=int(((gain<1)&(mass>peak)).sum()),
                max_usage=float(ratio.max()),mean_usage=float(ratio.mean()),
                mass_fraction=float((b/self.alpha).mean()),peak_fraction=float((a/self.alpha).mean()),
                min_gain=float(gain.min()))
