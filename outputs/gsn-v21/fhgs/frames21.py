"""Re-render every historical holdout after sealing all D19 branch transactions."""
import json,io,gc,time
from unittest.mock import patch
from fit20 import (D,base,live_render,setup,read,dump,sha,job,SCENES,FIELDS,load_views,
                   np,torch,_C)
from utils.training import _ssim
from core.model import GaussianModel
from export21 import J,ARMS,original,digest,cases

def model(y):
    # Reconstruct renderer parameters from binary PLY layout, with no model-side state.
    x=torch.as_tensor(y,device='cuda')
    m=GaussianModel(3,32,device=torch.device('cuda'))
    m.active_sh_degree=3
    for k,p in dict(_xyz=x[:,:3],_features_dc=x[:,None,6:9],
                    _features_rest=x[:,9:54].reshape(-1,3,15).transpose(1,2),
                    _opacity=x[:,54:55],_scaling=x[:,55:57],_rotation=x[:,57:61],
                    _snn_sh_weights=x[:,93:109],_snn_thresholds=x[:,109:]).items():
        setattr(m,k,torch.nn.Parameter(p.contiguous(),requires_grad=False))
    m._semantic=x[:,61:93].contiguous()
    return m

def visible(m,d,v,ix,n):
    # Exact adjoint of color compositing for a unit field. Sum weights across the family.
    c=torch.ones_like(m._xyz,requires_grad=True)
    y=live_render(d.cam[v],m,d.pipe,d.bg,override_color=c)['render']
    w=torch.autograd.grad(y[0].sum(),c)[0][:,0].contiguous()
    return w.new_zeros(n).scatter_add_(0,ix,w)

@torch.no_grad()
def render(m,d,v):
    raster=_C.rasterize_gaussians
    result=[]
    def intercept(*args):
        raw=raster(*args)
        result.append(raw[2])
        return raw
    with patch.object(_C,'rasterize_gaussians',intercept):
        out=live_render(d.cam[v],m,d.pipe,d.bg)
    rgb=out['render'].clamp(0,1)
    alpha=out['rend_alpha']
    err=rgb-d.gt[v]
    assert len(result)==1 and result[0].shape[0]==32
    stat=torch.stack([-10*torch.log10(err.square().mean()),_ssim(rgb,d.gt[v],d.window,11,3),
                err.abs().mean(),.5*(err.diff(dim=1).abs().mean()+err.diff(dim=2).abs().mean()),
                alpha.mean(),(alpha>=.5).float().mean(),(alpha==0).float().mean()])
    return stat,result[0],alpha

def score(m,d,v,ix,n,reference=None):
    mass=visible(m,d,v,ix,n)
    stat,f,alpha=render(m,d,v)
    if reference is None:
        reference=(f,mass,alpha)
    f0,m0,a0=reference
    present=m0>0
    denominator=m0.sum()
    assert denominator>0
    extras=torch.stack([(f-f0).norm()/f0.norm().clamp_min(1e-12),
          (mass>0).sum(),((mass>0)&present).sum()/present.sum(),
          torch.minimum(mass,m0).sum()/denominator,
          (mass-m0).abs().sum()/denominator,
          (alpha-a0).abs().mean(),(mass.sum()-alpha.sum()).abs()/alpha.sum()])
    values=torch.cat([stat,extras]).cpu().tolist()
    assert np.isfinite(values).all() and values[-1]<5.e-5,values
    metrics=dict(zip('psnr ssim mae edge_mae alpha coverage zero relative_feature_error visible_uids '
                   'visible_recall shared_mass mass_l1 alpha_mae adjoint_error'.split(),values))
    return metrics,reference

def render_field(s,t,d,expected):
    started=time.monotonic()
    name=job(s,t)
    f=J/'models'/name
    info=json.loads(f.with_suffix('.json').read_text())
    assert set(d.held).isdisjoint(info['train']) and not d.train
    payload=f.with_suffix('.npz').read_bytes()
    assert sha(payload)==info['payload_sha']
    h,x,roots=original(s,t)
    assert digest(h,x)==info['base']
    n=len(x)
    fields={'D19':(model(x),torch.arange(n,device='cuda'))}
    with np.load(io.BytesIO(payload)) as proposal:
        for arm,hh,y,uid,rec in cases(s,t,h,x,roots,proposal):
            assert rec==info['results'][arm]
            fields[arm]=(model(y),torch.as_tensor(uid,device='cuda').long())
    assert tuple(fields)==('D19',*ARMS)
    rows=[]
    for v in d.held:
        ref=None
        for arm,(m,uid) in fields.items():
            met,ref=score(m,d,v,uid,n,ref)
            if arm=='D19':
                base=expected[s,t,v]
                assert max(abs(met[k]-float(base[k]))for k in 'psnr ssim alpha coverage'.split())<1.e-5
            rows.append(dict(scene=s,teacher=t,arm=arm,view=v,n=len(uid),**met))
        del ref
    dump(J/'metrics'/(name+'.csv'),rows)
    print(name,len(rows),'frames',round(time.monotonic()-started,2),'s',round(torch.cuda.max_memory_allocated()/2**20),'MiB',flush=True)

def seal():
    record={}
    for s in SCENES:
        for t in FIELDS:
            n=job(s,t)
            f=J/'models'/n
            raw=f.with_suffix('.json').read_bytes()
            j=json.loads(raw)
            assert j['script']==sha((J/'branches21.py').read_bytes())
            assert j['payload_sha']==sha(f.with_suffix('.npz').read_bytes())
            record[n]=sha(raw)
    stamp=J/'branches_sealed.json'
    if stamp.exists():
        assert json.loads(stamp.read_text())==record
    else:
        stamp.write_text(json.dumps(record,indent=1))

if __name__=='__main__':
    seal()
    driver=setup()
    expected={(r['scene'],r['teacher'],int(r['view'])):r for r in read(D/'base_frames.csv')
              if r['stage']=='D19' and r['split']=='held'}
    assert len(expected)==172
    for s in SCENES:
        todo=[t for t in FIELDS if not (J/'metrics'/(job(s,t)+'.csv')).exists()]
        if not todo: continue
        d=load_views(s,True)
        for t in todo:
            torch.cuda.reset_peak_memory_stats()
            render_field(s,t,d,expected)
            gc.collect()
        del d
        gc.collect()
        torch.cuda.empty_cache()
