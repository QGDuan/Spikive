"""Compare nonlinear attenuation with equal starting opacity and first derivative."""
from directional import *
from pack import ARMS,check_lock,read_model,apply_delta,digest,stamp,write
from utils.training import _ssim
A=Path(__file__).resolve().parent
LINKS=['logistic','beer','odds']
STEPS_ACT=48
PEAK=.025
def physical(sc,t):
    src=R.parent/f'ply/{sc}/{t}.ply';h,x=ply(src)
    base,q,info=read_model(sc,t,h,x)
    y=apply_delta(q,base,'R17')
    assert digest(h,y)==info['results']['R17']['ply_sha']
    m=from_ply(src,3)
    m._features_dc[:,0].copy_(torch.tensor(y[:,6:9],device='cuda'))
    m._features_rest[:,:3].copy_(torch.tensor(y[:,9:54].reshape(len(x),3,15).transpose(0,2,1)[:,:3],device='cuda'))
    assert np.array_equal(matrix(x,m),y)
    assert not m._semantic.requires_grad
    return m,info

def inv_softplus(x):
    return x+torch.log(-torch.expm1(-x))
def make(a0,law):
    # Return a logit. Native render/sigmoid and alpha splatting are identical in all arms.
    # Below, the derivative of the returned logit with respect to u at 0 is 1.
    if law=='logistic':return lambda u:a0+u
    if law=='beer':
        tau=F.softplus(a0);s=torch.sigmoid(a0)/tau;base=inv_softplus(tau)
        def beer(u):
            return a0+(inv_softplus(tau*torch.exp(s*u))-base)
        return beer
    assert law=='odds'
    odds=torch.exp(a0);r=inv_softplus(odds)
    s=odds/(-torch.expm1(-odds));base=torch.log(F.softplus(r,threshold=40))
    def oddslog(u):
        return a0+(torch.log(F.softplus(r+s*u,threshold=40).clamp_min(torch.finfo(a0.dtype).tiny))-base)
    return oddslog

def calibrate_link(a0,law):
    trans=make(a0,law)
    # Shared bounded trust region for all laws. Max raw Adam path here is well below 1.
    return lambda raw:trans(torch.tanh(raw))

def analytic():
    x=torch.linspace(-5,20,1211,dtype=torch.float64)[:,None]
    rows=[]
    for name in LINKS:
        fn=calibrate_link(x,name)
        u=torch.zeros_like(x,requires_grad=True)
        y=fn(u)
        g=torch.autograd.grad(y.sum(),u)[0]
        au=torch.linspace(-2,2,57,dtype=torch.float64)[None]
        v=torch.sigmoid(fn(au))
        cc=(torch.sigmoid(x)-(-torch.expm1(-F.softplus(x)))).abs().max().item()
        r=dict(law=name,max_logit_error=float((y.detach()-x).abs().max()),max_slope_error=float((g-1).abs().max()),
             max_exact_identity_error=cc,finite=bool(torch.isfinite(v).all()),mono=bool((v.diff(dim=1)>=0).all()),
             max_curve_delta=float((v-torch.sigmoid(x+au.tanh())).abs().max()))
        assert r['max_logit_error']==0 and r['max_slope_error']<1.e-12 and r['finite'] and r['mono'],r
        rows.append(r)
    return rows

def groups(d):
    # The split is internal to the opacity update only. Existing R17 saw the whole train list.
    val=d.train[::5]
    fit=[v for v in d.train if v not in val]
    order=order_of(fit,STEPS_ACT,2640)
    assert set(order)==set(fit) and not set(order)&set(val)
    return fit,val,order
def objective(y,gt,window):
    e=y-gt
    return .65*(e.square()+(4./255)**2).sqrt().mean()+.15*e.square().mean()/(16./255)+.2*(1-_ssim(y,gt,window,11,3))

def fit_opacity(m,d,law,a0,order):
    raw=torch.nn.Parameter(torch.zeros_like(a0));link=calibrate_link(a0,law)
    m._opacity=raw
    m.opacity_activation=lambda u:torch.sigmoid(link(u))
    opt=torch.optim.Adam([raw],lr=PEAK,eps=1e-10,fused=True)
    assert torch.equal(m.get_opacity,torch.sigmoid(a0))
    trace=[]
    try:
        for j,v in enumerate(order):
            opt.param_groups[0]['lr']=PEAK*(.1+.9*math.cos(.5*math.pi*j/STEPS_ACT)**2)
            opt.zero_grad(set_to_none=True);pred=rgb(d,m,v)
            loss=objective(pred,d.gt[v],d.window)
            loss.backward();opt.step()
            if j in (0,STEPS_ACT//2,STEPS_ACT-1):trace.append(float(loss.detach()))
            del pred,loss
        proposal=raw.detach().to(torch.float16)
        assert torch.isfinite(proposal).all() and m._semantic.grad is None
        return proposal,trace
    finally:
        m._opacity=torch.nn.Parameter(a0.clone(),requires_grad=False)
        m.opacity_activation=torch.sigmoid

def install(m,a0,law,proposal):
    z=calibrate_link(a0,law)(proposal.float())
    assert torch.isfinite(z).all()
    m._opacity.copy_(z)
    return z

@torch.no_grad()
def measurements(m,d,sc,t,stage,views,part):
    stats=[]
    for v in views:
        o=render(d.cam[v],m,d.pipe,d.bg)
        pred=o['render'].clamp(0,1);e=pred-d.gt[v];al=o['rend_alpha']
        stats.append(torch.stack([-10*torch.log10(e.square().mean()),_ssim(pred,d.gt[v],d.window,11,3),e.abs().mean(),
            .5*(e.diff(dim=1).abs().mean()+e.diff(dim=2).abs().mean()),al.mean(),(al>=.5).float().mean(),objective(pred,d.gt[v],d.window)]))
    vals=torch.stack(stats).cpu().numpy()
    return [dict(scene=sc,teacher=t,stage=stage,split=part,view=v,
              **dict(zip(['psnr','ssim','mae','edge_mae','alpha','coverage','objective'],map(float,r)))) for v,r in zip(views,vals)]
if __name__=='__main__':
    print(analytic());driver=session()
    sc='scan24';t='sam1'
    d=load_views(sc);m,info=physical(sc,t)
    fit,val,order=groups(d);a0=m._opacity.detach().clone()
    for law in LINKS:
        start=time.monotonic()
        raw,trace=fit_opacity(m,d,law,a0,order)
        z=install(m,a0,law,raw)
        print(law,trace,round(time.monotonic()-start,2),float(raw.abs().max()),float((m.get_opacity-torch.sigmoid(a0)).abs().mean()),measurements(m,d,sc,t,law,val,'val')[0])
