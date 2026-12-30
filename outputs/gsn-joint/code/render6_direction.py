"""Additional trial. Local angular information from V5's exact differentiable renderer.
All sensitivity estimation uses the same training cameras as the 240-step fit.
No per-scene settings, gate fitting or held-out selections.
"""
import torch,numpy as np,time
from render6_apply import digest
C0=.28209479177387814
def prior(s,gt,render,ssim,model,R,out):
    import json
    baseline=json.loads((out/'verify.json').read_text())
    assert sorted(gt)==baseline['train'] and not set(baseline['held'])&set(gt)
    with np.load(out/(s+'.npz'))as d:
        assert digest(d['delta'])==baseline['update_sha256']
        fitted=torch.as_tensor(d['delta'].astype('f4'),device='cuda')
    n=len(fitted)
    sums=torch.zeros((n,2),device='cuda')
    info=torch.zeros((n,4,4),device='cuda')
    gsum=torch.zeros((n,4,3),device='cuda')
    noise=torch.zeros((n,),device='cuda')
    model._features_dc.requires_grad_(True)
    for idx in sorted(gt):
        c=R.camera(idx)
        y=gt[idx]
        x=render(idx)['render']
        # The derivative of total image RGB with respect to SH0 is C0 times
        # sum(T alpha), except clamped negative color channels with zero derivative.
        u=torch.autograd.grad(x.sum(),model._features_dc,retain_graph=True)[0][:,0].mean(1)/C0
        assert bool(torch.all(u>=0))
        with torch.no_grad():
            a=x.detach().clamp(0,1);m=(a*a).mean((1,2),keepdim=True)
            gain=1+((y-a)*a).mean((1,2),keepdim=True)/(2*m+1e-8)
        z=x*gain
        loss=.8*((z-y).square()+(8./255)**2).sqrt().mean()+.2*(1-ssim(z,y))
        d=torch.autograd.grad(loss,model._features_dc)[0][:,0]
        with torch.no_grad():
            dx=torch.nn.functional.normalize(model._xyz-c.camera_center[None],dim=1)
            # Order of the four real appearance SH basis functions, unit length.
            b=torch.cat([torch.full_like(dx[:,:1],.5),dx[:,[1,2,0]]*dx.new_tensor([-.866025403784,.866025403784,-.866025403784])],1)
            sums[:,0]+=u;sums[:,1]+=u.square()
            info+=u[:,None,None]*(b[:,:,None]*b[:,None,:])
            grad=b[:,:,None]*d[:,None,:]
            gsum+=grad
            noise+=grad.square().sum((1,2))
        del x,z,loss,d,grad
    model._features_dc.requires_grad_(False)
    with torch.no_grad():
        info*= (sums[:,0]/sums[:,1].clamp_min(1e-16))[:,None,None]
        assert torch.isfinite(info).all()
        # Ridge fit of the delta's observable component. Solution of
        # ||B(x-delta)||_W^2 + ||x||^2 where W sums to the Kish effective view count.
        I=torch.eye(4,device=info.device)
        filt=torch.eye(4,device=info.device)-torch.linalg.inv(info+I)
        angular=filt@fitted
        # Normalized sum of pairwise alignments between different training views.
        # Conservative shrinkage only; same-camera gradient energy cannot create support.
        energy=gsum.square().sum((1,2))
        agree=(1.-noise/energy.clamp_min(1e-30)).clamp(0,1)
        agree=torch.where(noise>0,agree,0.)
        visible=sums[:,0]>0
        weights=info.diagonal(dim1=1,dim2=2).sum(1)
        d=dict(visibility=float(visible.float().mean()),median_effective_views=float(weights[visible].median()),
            mean_effective_views=float(weights[visible].mean()),mean_fraction_identifiable=float(filt.diagonal(dim1=1,dim2=2).sum(1)[visible].mean()/4),
            mean_agreement=float(agree[visible].mean()),positive_alignment=float((agree[visible]>0).float().mean()),
            base_energy=float(fitted.square().sum()),angular_energy=float(angular.square().sum()))
        assert d['angular_energy']<=d['base_energy']+1e-5
        # Both treatments apply to every GS in all scenes, without changes to geometry.
        return {'angular':angular,'consensus':angular*agree[:,None,None]},d
