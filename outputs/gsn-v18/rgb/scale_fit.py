"""Projected semantic-direction purity as an auxiliary for log radii on each frozen 3D field."""
from field18 import *
from pack18 import read_model as read_appearance, apply_delta, digest, stamp, write
import scale_pack as sp
from render9_backend import overlay
VERSION='conditional-purity-rgb-v1'
def input_model(sc,t):
    src=R.parent/f'ply/{sc}/{t}.ply'
    h,x=ply(src)
    y0,a,info=read_appearance(sc,t,h,x)
    y=apply_delta(a,y0)
    assert digest(h,y)==info['results']['R18']['ply_sha']
    m=from_ply(src,3)
    m._features_dc[:,0].copy_(torch.tensor(y[:,6:9],device='cuda'))
    m._features_rest[:,:3].copy_(torch.tensor(y[:,9:54].reshape(len(x),3,15).transpose(0,2,1)[:,:3],device='cuda'))
    assert digest(h,matrix(x,m))==digest(h,y)
    assert sha(m._semantic.cpu().numpy())==info['feature_sha'] and not m._semantic.requires_grad
    return m,x,info

def valid_colors(m):
    # Only rays with nonzero vectors count in the conditional feature distribution.
    valid=m._semantic.square().sum(1)>1e-12
    return valid.float()[:,None].expand(-1,3).contiguous()
def purity(out,weight=None):
    mass=out['render'][0]
    if weight is None:weight=mass.detach()
    # Zero contribution after an intervention scores zero on baseline support.
    flow=out['frozen_render']
    p=flow.square().sum(0)/mass.clamp_min(1e-6).square()
    return ((p-1)*weight).sum()/weight.sum().clamp_min(1e-12),mass
def per_view(m,d,v,fn,colors):
    q=fn(d.cam[v],m,d.pipe,d.bg,override_color=colors)
    p,_=purity(q)
    gp=torch.autograd.grad(p,m._scaling)[0]
    radius=q['radii'].float()
    del q
    pred=rgb(d,m,v).clamp(0.,1.)
    value=-(pred-d.gt[v]).square().mean()
    gr=torch.autograd.grad(value,m._scaling)[0]
    return gp,gr,radius,p.item(),value.item()
@torch.no_grad()
def finite_diff(m,d,v,fn,colors,gp,gr,rad):
    base=m._scaling.clone()
    r=fn(d.cam[v],m,d.pipe,d.bg,override_color=colors)
    _,w=purity(r)
    stats={}
    for mode,g in (('pure',gp),('rgb',gr)):
        u=normalize(g[None])/(15+rad[:,None])
        derivative=float((g*u).sum());val=[]
        for sign in (-1,1):
            m._scaling.copy_(base+.25*sign*u)
            if mode=='pure':
                q=fn(d.cam[v],m,d.pipe,d.bg,override_color=colors)
                val.append(float(purity(q,w)[0]))
            else:
                pred=rgb(d,m,v).clamp(0.,1.)
                val.append(float(-(pred-d.gt[v]).square().mean()))
        m._scaling.copy_(base)
        gap=(val[1]-val[0])/.5
        stats[mode]=dict(gradient=derivative,secant=gap)
    return stats
def dot(a,b):
    return (a*b).sum(1,keepdim=True)
def normalize(g):
    # Use the same scalar for both tangent axes, preserving each local descent direction.
    energy=g.square().sum(2,keepdim=True).mean(0)
    pooled=energy.sum()/(energy>0).sum().clamp_min(1)
    return g.mean(0)/(energy+pooled).clamp_min(1.e-30).sqrt()
def interventions(Gp,Gr,radii):
    p=normalize(torch.stack(Gp))
    r=normalize(torch.stack(Gr))
    n=len(Gp)
    limit=.5/(n+torch.stack(radii).amax(0))[:,None]
    pr=dot(p,r)
    q=p-r*pr.clamp_max(0)/dot(r,r).clamp_min(1.e-24)
    q=q*(dot(r,r)/dot(q,q).clamp_min(1.e-24)).clamp_max(1.).sqrt()
    # Each of the two joint terms is bounded by limit. RGB and semantics are symmetric diagnostics.
    active=(dot(p,p)>0)&(dot(r,r)>0)
    stats=dict(nonzero=int(active.sum()),conflict=int(((pr<0)&active).sum()),min_aligned_dot=float(dot(q,r).min()),
        radius_limit=float(limit.max()),common_mean=float(limit.mean()),n_expand=int((p>0).sum()),n_contract=int((p<0).sum()))
    assert stats['min_aligned_dot']>-1.e-5
    return (limit*p,limit*r,limit*(r+q)),stats
def run(sc,t,d,fn):
    tic=time.monotonic();torch.cuda.reset_peak_memory_stats()
    m,x,info=input_model(sc,t)
    key=job(sc,t);dest=sp.ROOT/'models'/key
    teachers=cameras(sc)[4]
    assert len(teachers)==15 and set(teachers)<=set(d.train) and not d.held
    colors=valid_colors(m)
    m._scaling.requires_grad_(True)
    a=[];b=[];k=[];values=[]
    for v in teachers:
        p,r,rad,sv,cv=per_view(m,d,v,fn,colors)
        if not a: fd=finite_diff(m,d,v,fn,colors,p,r,rad)
        a.append(p);b.append(r);k.append(rad)
        values.append([v,sv,cv])
    steps,stats=interventions(a,b,k)
    raw=sp.encode([s.cpu().numpy() for s in steps])
    z=sp.decode(raw,len(x))
    stats.update(missing_vectors=int((colors[:,0]==0).sum()),finite_diff=fd,
        step_rms=[float((g**2).mean()**.5)for g in z],step_max=[float(abs(g).max())for g in z])
    assert all(np.array_equal(s.cpu().numpy().astype('<f2').astype('<f4'),v)for s,v in zip(steps,z))
    assert np.array_equal(x[:,55:57],m._scaling.detach().cpu().numpy())
    assert not m._semantic.requires_grad and m._semantic.grad is None
    out=dict(method=VERSION,scene=sc,teacher=t,n=len(x),train=teachers,appearance=info['results']['R18']['ply_sha'],
        feature=info['feature_sha'],optics=sha(x[:,54:61]),xyz=sha(x[:,:3]),details=stats,values=values,
        payload=sha(raw),bytes=len(raw),log_scale_hash={arm:sha(sp.apply_scale(x,z,arm))for arm in sp.INTERVENTIONS},
        seconds=time.monotonic()-tic,peak_mib=torch.cuda.max_memory_reserved()/2**20,sealed=stamp())
    write(dest.with_suffix('.zst'),raw);write(dest.with_suffix('.json'),json.dumps(out,indent=1).encode())
    print('scale',key,round(out['seconds'],3),out['peak_mib'],len(raw),stats['step_rms'],fd,flush=True)
if __name__=='__main__':
    assert not (sp.ROOT/'lock.json').exists()
    sp.check_lock()
    drv=session();fn=overlay()
    start=stamp()
    for sc in SCENES:
        d=load_views(sc)
        for t in FIELDS:
            run(sc,t,d,fn);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    lock=dict(method=VERSION,base=sha((HERE/'lock.json').read_bytes()),start=start,sealed=stamp(),files=sp.roster(),arms=sp.INTERVENTIONS,
        protocol='Independent diagnostic after RGB fit. Fifteen training views, fixed R18 appearance and geometry except for log-radii. Compare semantic gradient, reversal, RGB only and RGB with projected semantic gradient on held views. No substitution for R18.')
    write(sp.ROOT/'lock.json',json.dumps(lock,indent=1).encode())
    print('scale lock',lock['sealed'])
