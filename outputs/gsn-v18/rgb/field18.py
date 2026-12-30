"""Training and diagnostics for fixed-topology appearance refinements."""
from directional import *
from utils.training import _ssim
import pack as old
HERE=Path(__file__).resolve().parent
def field(sc,t):
    src=R.parent/f'ply/{sc}/{t}.ply'
    m=from_ply(src,3);h,x=ply(src);ref=meta(src)
    y0,c,info=old.read_model(sc,t,h,x);y=old.apply_delta(c,y0,'R17')
    assert old.digest(h,y)==info['results']['R17']['ply_sha']
    m._features_dc[:,0].copy_(torch.tensor(y[:,6:9],device='cuda'))
    m._features_rest[:,:3].copy_(torch.tensor(y[:,9:54].reshape(len(x),3,15).transpose(0,2,1)[:,:3],device='cuda'))
    assert not any(v.requires_grad for v in [m._semantic,m._xyz,m._features_dc,m._features_rest,m._snn_sh_weights,m._snn_thresholds])
    assert old.digest(h,matrix(x,m))==old.digest(h,y)
    return m,h,x,ref,y

def losses(y,gt,d):
    # Angular and photometric terms are measured in the same linearized compositing space.
    e=y-gt
    h=lambda r:(r.square()+(1./255)**2).sqrt().mean()
    return torch.stack([e.square().mean(),1-_ssim(y,gt,d.window,11,3),h(e),.5*(h(e.diff(dim=1))+h(e.diff(dim=2)))])

def gradient(y,gt,d):
    z=y.detach().requires_grad_(True)
    loss=losses(z,gt,d)
    L=loss.clamp_min(1e-15).log().mean()
    g=torch.autograd.grad(L,z)[0]
    # each contributing view is a measurement. Scale so a common error has unit response.
    # use RMS rather than max. Robust gradients have a smaller intensity bandwidth.
    e=gt-z.detach()
    v=-g*e.numel()
    return v*(v*e).mean().clamp_min(0)/v.square().mean().clamp_min(1e-16)

@torch.no_grad()
def view(y,gt,d):
    pred=y.clamp(0,1)
    e=pred-gt
    return torch.stack([-10*torch.log10(e.square().mean()),_ssim(pred,gt,d.window,11,3),e.abs().mean(),
        .5*(e.diff(dim=1).abs().mean()+e.diff(dim=2).abs().mean())])
