"""Semantic rank allocation at fixed FHGS densification budget.

Only current training cameras and read-only features are observed. No gradients
or features are changed. The built-in clone/split/prune routines consume the
re-ranked geometric gradient buffer once, then discard it as usual.
"""
import csv
from pathlib import Path
import torch


def _keys(x):
    # Count families on-device. Bitwise keys are validated at construction.
    f=x.contiguous().view(torch.int32)
    return (f[:,0].long()<<32) ^ (f[:,1].long() & 0xffffffff)


class SemanticDensity:
    @torch.no_grad()
    def __init__(self, trainer, log_path=None, stride=5):
        self.path=Path(log_path) if log_path is not None else None
        if self.path:self.path.parent.mkdir(exist_ok=True,parents=True)
        self.schedule=trainer.densification
        self.stride=stride
        self.rows=[]
        self.used=set()
        self.mass=self.span=self.views=None
        self.iteration=0
        f=trainer.gaussians.get_semantic
        if f.requires_grad:raise ValueError('Semantic features must be frozen')
        if f.dtype!=torch.float32 or f.ndim!=2 or f.shape[1]<2:raise ValueError('Expected FP32 features')
        # Verify two-channel keys only collapse exact duplicates. Fall back to
        # full-row comparisons if the data contain a collision.
        a=f.cpu().numpy()
        import numpy as np
        self.fast=(len(np.unique(_keys(f).cpu().numpy()))==
                   len(np.unique(a.view('V'+str(a.shape[1]*4)).ravel()))) if a.flags.c_contiguous else False

    @torch.no_grad()
    def observe(self,g,pkg,cam,t):
        self.iteration=t
        cfg=self.schedule
        if t>=cfg.densify_until_iter or t<=cfg.densify_from_iter or t%self.stride:return
        name=cam.image_name
        if name in self.used:return
        self.used.add(name)
        X=g.get_xyz.detach()
        if self.mass is None:
            self.mass=X.new_zeros(len(X));self.span=torch.zeros_like(self.mass)
            self.views=torch.zeros_like(self.mass)
        # Camera matrices in GaussianNeurons use right multiplication.
        P=cam.full_proj_transform
        uvz=X@P[:3,(0,1,3)]+P[3,(0,1,3)]
        z=uvz[:,2]
        w,h=int(cam.image_width),int(cam.image_height)
        u=((uvz[:,0]/z.clamp_min(.001)+1)*(.5*w)).floor().long()
        v=((uvz[:,1]/z.clamp_min(.001)+1)*(.5*h)).floor().long()
        inside=(u>=0)&(u<w)&(v>=0)&(v<h)&(z>.01)&pkg['visibility_filter']
        u=u.clamp(0,w-1);v=v.clamp(0,h-1)
        xy=v*w+u
        a=pkg['rend_alpha'].flatten()[xy]
        d=pkg['surf_depth'].flatten()[xy]
        # The rendered depth suppresses occluded centers. A weak alpha or a
        # disagreement of more than 10% in depth contributes no support.
        rel=(z-d).abs()/z.clamp_min(.001)
        support=inside & (a>.1) & (rel<.10)
        q=torch.where(support,(1.-10*rel)*a,0.)
        step=(pkg['radii'].long()//3).clamp(2,12)
        # Probe two orthogonal axes at alternate samples. Center and both
        # sides must be valid teacher vectors for a local contrast to count.
        if len(self.used)%2:
            left=v*w+(u-step).clamp_min(0);right=v*w+(u+step).clamp_max(w-1)
        else:
            left=(v-step).clamp_min(0)*w+u;right=(v+step).clamp_max(h-1)*w+u
        teacher=pkg['semantic'].flatten(1).T
        feature=g.get_semantic
        norm=feature.norm(dim=1).clamp_min(1.e-6)
        def cosine(p):
            f=teacher[p]
            r=f.norm(dim=1)
            return (f*feature).sum(1)/(norm*r.clamp_min(1.e-6)),r>1.e-6
        c,c_ok=cosine(xy);lo,l_ok=cosine(left);hi,h_ok=cosine(right)
        top=torch.maximum(c,torch.maximum(lo,hi))
        low=torch.minimum(c,torch.minimum(lo,hi))
        valid=c_ok & l_ok & h_ok & (top>.55)
        span=((top-low-.015)/.18).clamp(0.,1.)
        # Normalize away the power of common opacity in each FHGS penalty.
        den=a.clamp_min(.1)
        gt=pkg['rend_fgt_dist'].flatten()[xy]/den
        cf=pkg['rend_fcf_dist'].flatten()[xy]/den.square()
        conflict=(.50*gt+2*cf).clamp(0.,1.)
        evidence=torch.where(valid,q,0.)
        self.mass.add_(evidence)
        self.views.add_(evidence>0)
        self.span.add_(torch.nan_to_num(evidence*span*(.5+.5*conflict)))

    def clear(self):
        self.mass=self.span=self.views=None
        self.used.clear()

    @torch.no_grad()
    def allocate(self,g,threshold,extent):
        f=g.get_semantic
        if f.requires_grad:raise RuntimeError('training changed frozen flag')
        n=len(f)
        if self.mass is None or n!=len(self.mass):
            self.clear()
            return
        scalar=g.xyz_gradient_accum.flatten()/g.denom.flatten().clamp_min(1)
        fixed=scalar>=threshold
        eligible=self.views>=2
        edge=torch.where(eligible,self.span/(self.mass+1.),0.).clamp(0.,1.)
        sizes=g.get_scaling
        major=sizes.max(dim=1).values
        ratio=major/sizes.min(dim=1).values.clamp_min(1.e-10)
        keys=_keys(f) if self.fast else f
        _,groups,count=torch.unique(keys,return_inverse=True,return_counts=True,dim=None if self.fast else 0)
        family=count[groups]
        # Only penalize highly anisotropic members of a large frozen family.
        pressure=((family.float()/max(64,.005*n)-1.)/3.).clamp(0.,1.)
        thin=((ratio-16.)/48.).clamp(0.,1.)
        risk=thin*pressure*(1.-edge)
        # Give precedence to useful geometric gradients near teacher contrast.
        # A point with zero gradient or less than half the threshold cannot win.
        score=scalar*(1.+.80*edge)*(1.-.96*risk)
        # Pure reallocation: never exceed the original number of births.
        # If a repetitive low-value proposal has no other adequate candidate,
        # reserve that budget rather than making an unproductive duplicate.
        cap=int(fixed.sum().item())
        candidates=score>=threshold
        if cap and cap<n:
            chosen=torch.topk(score,cap,sorted=False).indices
            selected=torch.zeros_like(fixed)
            selected[chosen]=True
            selected.logical_and_(candidates)
        else:selected=fixed & candidates
        add=selected&~fixed;drop=fixed&~selected
        clone=major<=g.percent_dense*extent
        counts=torch.stack([selected.sum(),add.sum(),drop.sum(),eligible.sum(),(edge>0).sum(),
                  (risk>.5).sum(),(fixed & (risk>.5)).sum(),(selected & (risk>.5)).sum(),
                  (selected&clone).sum(),count.max()]).tolist()
        rec=dict(iteration=self.iteration,points=n,cameras=len(self.used),threshold=float(threshold),budget=cap)
        rec.update(dict(zip('selected promoted demoted supported contrast thin_large old_thin new_thin clones max_family'.split(),counts)))
        rec['unique_semantic']=len(count)
        rec['priority_accepted']=float(edge[selected].sum().item()/max(1,counts[0]))
        rec['priority_original']=float(edge[fixed].sum().item()/max(1,cap))
        self.rows.append(rec)
        if self.path:
            first=len(self.rows)==1
            with self.path.open('w' if first else 'a',newline='') as out:
                w=csv.DictWriter(out,list(rec))
                if first:w.writeheader()
                w.writerow(rec)
        # Both built-in selection masks test only >= threshold. Encode a
        # margin to keep a promoted candidate above it after division.
        g.xyz_gradient_accum[drop]=0.
        g.xyz_gradient_accum[add]=(1.25*threshold)*g.denom[add]
        self.clear()

    def summary(self):
        keys=('budget','selected','promoted','demoted','old_thin','new_thin','clones')
        return dict(events=len(self.rows),stride=self.stride,exact_key=self.fast,
                    **{k:sum(r[k] for r in self.rows) for k in keys})


def install(trainer, log_path=None, stride=5):
    """Install once on the fully configured trainer before run()."""
    if hasattr(trainer,'semantic_density'):raise ValueError('already installed')
    g=trainer.gaussians
    ctl=SemanticDensity(trainer,log_path,stride)
    old_loss=trainer.loss_computer
    old_densify=g.densify_and_prune
    def observe(pkg,cam,i):
        ctl.observe(g,pkg,cam,i)
        return old_loss(pkg,cam,i)
    def select(max_grad,min_opacity,extent,max_screen_size):
        ctl.allocate(g,max_grad,extent)
        return old_densify(max_grad,min_opacity,extent,max_screen_size)
    trainer.loss_computer=observe
    g.densify_and_prune=select
    trainer.semantic_density=ctl
    return ctl
