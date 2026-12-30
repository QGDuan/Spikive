"""Matched continuation of each V14 PLY with or without trainable topology.
No masks, reference click locations or other model responses enter either branch.
"""
from data15 import *
import time,math,gc,torch,ast
from score_rbf import setup_device
from cuda_check import mkcam,from_ply
from core.renderer import render
from utils.training import _ssim,create_window
from utils.math import build_rotation
exec(compile(ast.Module([n for n in ast.parse((T/'code/r10_train.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('get_params','matrix','order_of')],type_ignores=[]),'r10_train_functions','exec'))
STEPS=1200
CUTS=(120,420,STEPS)
PARAMS=['_xyz','_scaling','_rotation','_features_dc','_opacity','_features_rest','_snn_sh_weights','_snn_thresholds']
def prepare(sc):
    root,inputs,train,held,teachers,photos=cameras(sc)
    cam={};gt={};zeros={}
    for i,v in inputs.items():
        rgb=np.array(Image.open(root/'images_undistorted'/v[0]).convert('RGB'),dtype='u1')
        assert sha(rgb)==photos[i]['sha']
        gt[i]=torch.tensor(rgb,device='cuda').permute(2,0,1).contiguous().float().div_(255)
        cam[i]=mkcam(root,v)
        hw=tuple(rgb.shape[:2])
        if hw not in zeros:zeros[hw]=torch.zeros((32,*hw),device='cuda')
        cam[i]._semantic_cpu=cam[i]._semantic_cuda_cache=zeros[hw]
    centers=torch.stack([cam[i].camera_center for i in teachers])
    radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    order=order_of(train,STEPS,2640)
    assert set(order)==set(train) and set(order).isdisjoint(held)
    return SimpleNamespace(**dict(cam=cam,gt=gt,train=train,held=held,teachers=teachers,order=order,radius=radius,
        window=create_window(11,3).cuda(),bg=torch.zeros(3,device='cuda'),pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)))
@torch.no_grad()
def measure(m,d,sc,t,stage,n,rows):
    st=time.monotonic();vals=[]
    for v in d.held+d.train:
        out=render(d.cam[v],m,d.pipe,d.bg)
        y=out['render'].clamp(0,1);err=y-d.gt[v]
        al=out['rend_alpha']
        val=torch.stack([-10*torch.log10(err.square().mean()),_ssim(y,d.gt[v],d.window,11,3),err.abs().mean(),
            .5*(err.diff(dim=1).abs().mean()+err.diff(dim=2).abs().mean()),al.mean(),(al>=.5).float().mean()])
        vals.append(val)
    vals=torch.stack(vals).cpu().numpy()
    for i,v in enumerate(d.held+d.train):
        rows.append(dict(scene=sc,teacher=t,stage=stage,step=n,points=len(m._xyz),view=v,split='hold' if v in d.held else 'train',
            **dict(zip(['psnr','ssim','mae','edge_mae','alpha','coverage'],map(float,vals[i])))))
    print(sc,t,stage,n,len(m._xyz),'hold',np.round(vals[:len(d.held)].mean(0)[:2],5),'train',np.round(vals[len(d.held):].mean(0)[:2],5),'validation',round(time.monotonic()-st,2))
@torch.no_grad()
def bifurcate(m,parent,used,score,sc,t,num,round_):
    # Directional scale derivatives and displacement in units of one tangent sigma
    # measure sensitivity to a split. Pool magnitude over train cameras to avoid cancellation.
    ok=(~used[parent])&(score.max(1).values>0)
    value,axis=score.max(1)
    ids=torch.topk(value.masked_fill(~ok,-1),num).indices
    assert bool(ok[ids].all())
    old=parent[ids];used[old]=True
    n=len(parent);ix=torch.cat([torch.arange(n,device='cuda'),ids])
    ax=axis[ids];size=m.get_scaling[ids,ax]
    frame=build_rotation(m._rotation[ids])
    tangent=frame[torch.arange(num,device='cuda'),:,ax]
    displacement=(.6*size)[:,None]*tangent
    aa=m.get_opacity[ids]
    # Integral of the composited pair with axes reduced to 0.8 sigma and means +/-0.6 sigma
    # is 2*k*b - k/2 * exp(-(0.6/k)^2)*b^2 in units of the original Gaussian area.
    k=.8;c=.5*k*math.exp(-(.6/k)**2)
    b=2*aa/(2*k+torch.sqrt((2*k)**2-4*c*aa))
    assert (b>0).all() and (b<1).all()
    for name in PARAMS:
        x=getattr(m,name)
        setattr(m,name,torch.nn.Parameter(x[ix].contiguous(),requires_grad=False))
    m._semantic=m._semantic[ix].contiguous()
    m._xyz[ids]-=displacement;m._xyz[n:]+=displacement
    j=torch.arange(n,n+num,device='cuda')
    m._scaling[ids,ax]+=math.log(k);m._scaling[j,ax]+=math.log(k)
    m._opacity[ids]=torch.logit(b);m._opacity[n:]=torch.logit(b)
    info=dict(round=round_,n_in=n,n_out=n+num,splits=num,eligible=int(ok.sum()),axis0=int((ax==0).sum()),median_shift=float(displacement.norm(dim=1).median()),median_sensitivity=float(value[ids].median()),op_mass_error=float((2*k*b-c*b*b-aa).abs().max()),parent_sha=sha(old.cpu().numpy()))
    print(sc,t,'split',info)
    return parent[ix],info
def phase(m,d,lo,hi,track,sc,t,arm,events):
    params=get_params(m)[:5]
    for p in params:p.requires_grad_(True)
    scale=1 if lo==0 else (.75 if lo==CUTS[0] else .5)
    rates=[scale*y for y in [1.6e-6*d.radius,5e-4,1e-4,.000625,.0025]]
    opt=torch.optim.Adam([dict(params=[p],lr=r) for p,r in zip(params,rates)],eps=1e-10,fused=True)
    total=torch.zeros_like(m._scaling)
    if track:
        with torch.no_grad():basis=build_rotation(m._rotation)[:,:,:2].contiguous()*m.get_scaling[:,None,:]
    assert m._semantic.grad is None and not m._semantic.requires_grad
    wall=time.monotonic()
    for i in range(lo,hi):
        v=d.order[i];ratio=.1+.9*math.cos(.5*math.pi*(i-lo)/(hi-lo))**2
        for group,r in zip(opt.param_groups,rates):group['lr']=r*ratio
        opt.zero_grad(set_to_none=True)
        out=render(d.cam[v],m,d.pipe,d.bg)
        y=out['render'];e=y-d.gt[v]
        loss=.8*(e.square()+(4./255)**2).sqrt().mean()+.2*(1-_ssim(y,d.gt[v],d.window,11,3))
        loss.backward()
        if track:
            with torch.no_grad():
                disp=(m._xyz.grad[:,:,None]*basis).sum(1)
                total.add_(torch.sqrt(disp.square()+m._scaling.grad.square()))
        opt.step()
        if i==lo or (i+1)%100==0 or i==hi-1:
            row=dict(scene=sc,teacher=t,arm=arm,iteration=i+1,phase_start=lo,view=v,n=len(m._xyz),loss=float(loss.detach()),peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-wall)
            events.append(row)
            print(sc,t,arm,i+1,round(row['loss'],6),round(row['seconds'],2),round(row['peak_mib']))
            assert math.isfinite(row['loss'])
        del out,y,e,loss
    opt.zero_grad(set_to_none=True)
    assert not m._semantic.requires_grad and m._semantic.grad is None
    return total
def run(sc,t,d):
    start=time.monotonic();tag=job(sc,t)
    src=V/f'ply/{sc}/{t}.ply'
    h,x=ply(src);ref=meta(src)
    assert sha(src.read_bytes())==ref['ply_sha']
    n=len(x);rows=[];events=[];splits=[]
    torch.cuda.reset_peak_memory_stats()
    m=from_ply(src,3)
    measure(m,d,sc,t,'U14',0,rows)
    score=phase(m,d,0,CUTS[0],True,sc,t,'both',events)
    prefix={k:getattr(m,k).detach().clone() for k in PARAMS};sem=m._semantic
    for arm in ('D15','X15'):
        if arm=='X15':
            for k,a in prefix.items():setattr(m,k,torch.nn.Parameter(a,requires_grad=False))
            m._semantic=sem
        parent=torch.arange(n,device='cuda');used=torch.zeros(n,dtype=torch.bool,device='cuda')
        sensitivity=score
        for j,(lo,hi)in enumerate(zip(CUTS,CUTS[1:])):
            if arm=='D15':
                parent,rec=bifurcate(m,parent,used,sensitivity,sc,t,n//12,j+1)
                splits.append(rec)
            sensitivity=phase(m,d,lo,hi,arm=='D15'and j==0,sc,t,arm,events)
        measure(m,d,sc,t,arm,STEPS,rows)
        index=parent.cpu().numpy().astype('<i4')
        y=matrix(x[index],m)
        assert np.array_equal(x[index,61:],y[:,61:]) and np.array_equal(x[index,9:54],y[:,9:54])
        dst=R/('split' if arm=='D15' else 'fixed')
        record=save(dst,sc,t,h,y,index if arm=='D15' else None,dict(source=ref['ply_sha'],steps=STEPS,arm=arm))
        print(tag,arm,'wrote',record['n'],record['feature_sha'])
        del y
        dump(Z/f'metrics/{tag}_rgb.csv',rows)
        dump(Z/f'metrics/{tag}_progress.csv',events)
    info=dict(scene=sc,teacher=t,seconds=time.monotonic()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
          train=d.train,held=d.held,teacher_views=d.teachers,rate_radius=d.radius,order_sha=sha(np.array(d.order,'<i4')),schedule=CUTS,steps=STEPS,source=ref,splits=splits)
    (Z/f'metrics/{tag}_train.json').write_text(json.dumps(info,indent=1))
    print('DONE',tag,round(info['seconds'],3))
if __name__=='__main__':
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(6550*2**20/torch.cuda.get_device_properties(0).total_memory)
    for sc in sys.argv[1:] or SCENES:
        todo=[t for t in FIELDS if not (Z/f'metrics/{job(sc,t)}_train.json').exists()]
        if not todo:continue
        d=prepare(sc)
        for t in todo:
            run(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
