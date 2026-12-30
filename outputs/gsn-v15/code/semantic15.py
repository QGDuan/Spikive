"""Matched causal probe of the original FHGS semantic losses on the same dense topology.
Only the 15 training teacher views can produce gradients. No instance labels, picks or masks.
"""
from train15 import *
from utils.training import _ssim
import torch.nn.functional as F
import tempfile,shutil,zstandard as zstd
D=Z/'semantic';D.mkdir(exist_ok=True)
N=120
# A matched 8-epoch probe on each one of the 32 models, before and after gradients.
def fg_loss(p):
    return .025*p['rend_fgt_dist'].mean()+.025*p['rend_fcf_dist'].mean()
def rgb_loss(y,x,d):
    return .8*(y-x).abs().mean()+.2*(1-_ssim(y,x,d.window,11,3))
def maps(sc,t,d):
    grid={}
    path=R.parent/'feature/grids32'/t/sc
    ref=json.loads((Z/f'metrics/{sc}_{t}_lift.json').read_text())
    assert sorted(ref['views'])==d.teachers
    for i in d.teachers:
        x=np.load(path/f'{i}.npy')
        assert sha(x)==ref['inputs'][str(i)]
        z=F.interpolate(torch.as_tensor(x[None],device='cuda'),size=d.gt[i].shape[1:],mode='bilinear',align_corners=False)[0].contiguous()
        grid[i]=z
    return grid
def project(d,m,i,grid):
    c=d.cam[i];old=c._semantic_cuda_cache
    if i in grid:c._semantic_cuda_cache=grid[i]
    try:return render(c,m,d.pipe,d.bg)
    finally:c._semantic_cuda_cache=old
@torch.no_grad()
def evaluate(d,m,sc,t,stage,grid,rows):
    measurements=[]
    for v in d.held+d.teachers:
        p=project(d,m,v,grid);a=p['rend_alpha'];im=p['render'].clamp(0,1);e=im-d.gt[v]
        stats=[-10*torch.log10(e.square().mean()),_ssim(im,d.gt[v],d.window,11,3),e.abs().mean(),.5*(e.diff(dim=1).abs().mean()+e.diff(dim=2).abs().mean()),
                a.mean(),(a>=.5).float().mean(),p['rend_fgt_dist'].mean(),p['rend_fcf_dist'].mean()]
        measurements.append(torch.stack(stats))
    vals=torch.stack(measurements).cpu().numpy()
    assert np.isfinite(vals).all()
    for j,v in enumerate(d.held+d.teachers):
        row=dict(scene=sc,teacher=t,stage=stage,view=v,split='held'if v in d.held else'train',**dict(zip('psnr ssim mae edge_mae alpha coverage Lgt Lcf'.split(),map(float,vals[j]))))
        if v in d.held:row['Lgt']=row['Lcf']=''
        rows.append(row)
    print(sc,t,stage,'hold',np.round(vals[:len(d.held),:2].mean(0),5),'train',np.round(vals[len(d.held):,[0,1,6,7]].mean(0),6))
def gradients(d,m,sc,t,grid):
    params=get_params(m)
    pars=[params[i]for i in (0,1,2,4)]
    stats=[]
    for i in d.teachers:
        p=project(d,m,i,grid)
        rgb=rgb_loss(p['render'],d.gt[i],d)
        s=fg_loss(p)
        a=torch.autograd.grad(rgb,pars,retain_graph=True)
        b=torch.autograd.grad(s,pars)
        for rgbx,semx in zip(a,b):
            dot=(rgbx*semx).sum(1);nr=rgbx.square().sum(1);ns=semx.square().sum(1)
            ok=(nr>0)&(ns>0)
            stats.append(torch.stack([ok.sum(),((dot<0)&ok).sum(),dot.sum(),nr.sum(),ns.sum(),
              (ns*(dot<0)).sum(),(semx>0).sum(),(semx<0).sum()]))
    rows=[]
    for i,x in enumerate(torch.stack(stats).double().cpu().numpy()):
        rows.append(dict(scene=sc,teacher=t,view=d.teachers[i//4],parameter=['xyz','log_scale','rotation','opacity_logit'][i%4],
                         **dict(zip('active opposing dot rgb2 sem2 opposing_sem2 positive negative'.split(),x))))
    assert sum(r['sem2']for r in rows)>0
    dump(D/f'{sc}_{t}_grads.csv',rows)
def run_probe(sc,t,d):
    tag=job(sc,t);src=Z/f'ply/{sc}/{t}.ply'
    start=time.monotonic();h,x=ply(src);a=meta(src)
    assert sha(src.read_bytes())==a['ply_sha']
    gr=maps(sc,t,d)
    order=order_of(d.teachers,N,0);assert all(order.count(v)==8 for v in d.teachers)
    rate=np.array([1.6e-6*d.radius,5e-4,1e-4,.000625,.0025])*.5
    rows=[];torch.cuda.reset_peak_memory_stats()
    for lab in ['RGB','FHGS']:
        m=from_ply(src,3)
        params=get_params(m)[:5]
        for p in params:p.requires_grad_(True)
        assert not m._semantic.requires_grad and m._semantic.grad is None
        if lab=='RGB':
            evaluate(d,m,sc,t,'start',gr,rows)
            gradients(d,m,sc,t,gr)
        opt=torch.optim.Adam([dict(params=[p],lr=float(r))for p,r in zip(params,rate)],eps=1e-10,fused=True)
        for j,v in enumerate(order):
            ratio=.1+.9*math.cos(.5*math.pi*j/N)**2
            for g,r in zip(opt.param_groups,rate):g['lr']=float(r*ratio)
            opt.zero_grad(set_to_none=True)
            p=project(d,m,v,gr)
            loss=rgb_loss(p['render'],d.gt[v],d)
            if lab=='FHGS':loss=loss+fg_loss(p)
            loss.backward();opt.step()
            del p,loss
        assert not m._semantic.requires_grad and m._semantic.grad is None
        assert sha(m._semantic.cpu().numpy())==a['feature_sha']
        del opt
        evaluate(d,m,sc,t,lab,gr,rows)
        # Save only changed columns. No extra copies of frozen fields.
        y=matrix(x,m)
        cols=[0,1,2,6,7,8,54,55,56,57,58,59,60]
        assert np.isfinite(y).all()
        delta=(y[:,cols].view('<u4')-x[:,cols].view('<u4')).copy(order='C')
        raw=delta.view('u1').reshape(len(x),len(cols),4).transpose(1,2,0).copy()
        path=R/f'probe/{tag}_{lab}.zst';path.write_bytes(zstd.ZstdCompressor(level=2).compress(raw))
        (R/f'probe/{tag}_{lab}.sha').write_text(sha(y))
        del y,m,params,raw,delta
    dump(D/f'{tag}_paired.csv',rows)
    (D/f'{tag}.json').write_text(json.dumps(dict(views=d.teachers,held=d.held,sha_model=a['ply_sha'],frozen=a['feature_sha'],exposures=N,order=sha(np.array(order,'<i4')),
       peak_mib=torch.cuda.max_memory_reserved()/2**20,seconds=time.monotonic()-start),indent=1))
    print('DONE',tag,round(time.monotonic()-start,2),round(torch.cuda.max_memory_reserved()/2**20))
if __name__=='__main__':
    (R/'probe').mkdir(exist_ok=True)
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(4500*2**20/torch.cuda.get_device_properties(0).total_memory)
    pending=[(sc,t)for sc in SCENES for t in FIELDS if not (D/f'{sc}_{t}.json').exists()]
    while pending:
        for sc,t in pending.copy():
            if not (Z/f'ply/{sc}/{t}.json').exists():continue
            d=prepare(sc);run_probe(sc,t,d);del d;gc.collect();torch.cuda.empty_cache()
            pending.remove((sc,t))
        if pending:time.sleep(6)
