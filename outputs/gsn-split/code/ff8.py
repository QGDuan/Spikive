"""Cross-scene, cross-camera trust in a fixed-topology RGB proposal.
Run from gsn-split with code/env8.sh. Stages collect, fit, evaluate.
No camera image is opened by the fitting stage. The first stage reads
the 15 training photos per scene. The last stage reads only 18 assessment
photos, after all MLP weights and pointwise confidences are frozen.
"""
import gc,hashlib,json,os,sys,time,tempfile,zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from archive5 import rebuild
from grid7 import plan,TMP
from teacher6 import Teacher6,BASE
from render6_apply import digest
from render6_train import photo_tensor,save_im
from table6 import read,write
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'render/ff8'
WORK=TMP/'ff8'
for p in (WORK,OUT,OUT/'models',OUT/'updates'):p.mkdir(exist_ok=True,parents=True)
FIELDS=('_xyz','_scaling','_rotation','_features_dc')
KEYS=('xyz','scale','quat','dc')
CAP=1880
def device():
    import score_rbf as S
    driver=S.setup_device()
    torch.cuda.set_per_process_memory_fraction(CAP*2**20/torch.cuda.get_device_properties(0).total_memory)
    return S,driver
def boot(sc,td,S):
    t=Teacher6(sc)
    assert t.views==plan[sc]['train'] and len(t.views)==15 and set(t.views).isdisjoint(plan[sc]['test'])
    d=Path(t.cfg['project'])
    if str(d)not in sys.path:sys.path[:0]=[str(d),str(d/'libs')]
    with zipfile.ZipFile(t.path)as z:(td/'base.ply').write_bytes(rebuild(z))
    (td/'config.json').write_text(json.dumps(dict(t.cfg,model=str(td/'base.ply'))))
    r=S.Renderer(td);m=r.m
    with np.load(BASE/f'models/aligned_dc_relief_{sc}.npz')as a,torch.no_grad():
        m._features_dc.copy_(torch.from_numpy(a['dc'].reshape(-1,1,3)))
    assert digest(m._semantic.detach().cpu().numpy())==t.meta['feature_sha256']
    return t,r
def image_view(r,i):
    x=photo_tensor(r.c['workspace'],r.v[i][0])
    camera=r.camera(i)
    camera._semantic_cuda_cache=torch.zeros((32,*x.shape[-2:]),device='cuda')
    try:pkg=r.render(camera,r.m,r.pipe,r.bg)
    finally:
        camera._semantic_cuda_cache=None
        r.cam.clear()
    return x,pkg
def invariant(m):
    return {k:digest(getattr(m,k).detach().cpu().numpy())for k in ('_semantic','_features_rest','_opacity','_snn_sh_weights','_snn_thresholds')}
def parameters(m):return tuple(getattr(m,k)for k in FIELDS)
def collect_one(sc,S,td):
    clock=time.monotonic();torch.cuda.reset_peak_memory_stats()
    t,r=boot(sc,td,S)
    m=r.m;fixed=invariant(m);params=parameters(m)
    for p in params:p.requires_grad_(True)
    centers=[]
    for i in t.views:
        centers.append(r.camera(i).camera_center.cpu());r.cam.clear()
    centers=torch.stack(centers)
    radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    assert radius>0
    n=t.n
    # Sufficient statistics of 3 interleaved groups. Never retain an image,
    # a pixel mask or a per-camera gradient after advancing to the next view.
    # 12 gradient components, 4 norms, visibility count, mass, mass^2.
    stats=torch.zeros((3,n,19),device='cpu')
    mult=(1.6e-6*radius,5.e-4,1.e-4,.0015)
    for k,i in enumerate(t.views):
        assert i in plan[sc]['train'] and i not in plan[sc]['test']
        gt,pkg=image_view(r,i);y=pkg['render']
        support=torch.autograd.grad(y.sum(),params[-1],retain_graph=True)[0][:,0].mean(1)/.28209479177387814
        # Channel gradients in RGB-step units. No 2D labels, click positions,
        # old graph or externally fitted feature channels enter the objective.
        loss=((y-gt).square()+(8./255)**2).sqrt().sum()
        gs=torch.autograd.grad(loss,params)
        with torch.no_grad():
            g=torch.cat([x.flatten(1)*s for x,s in zip(gs,mult)],1)
            norms=torch.stack([g[:,:9].norm(dim=1),g[:,9:].norm(dim=1)],1)
            a=torch.cat((g,norms,norms.square(),(support>0).float()[:,None],support[:,None],support[:,None].square()),1)
            assert bool(torch.isfinite(a).all()) and float(support.min())>=0
            stats[k%3]+=a.cpu()
        del a,norms,g,gs,loss,y,support,gt,pkg
    assert fixed==invariant(m) and all(p.grad is None for p in params)
    with torch.no_grad():
        scale=m._scaling
        scalar=torch.stack((m._opacity.flatten().sigmoid(),scale.mean(1)-np.log(radius),
                      (scale[:,0]-scale[:,1]).abs(),m._features_dc[:,0].norm(dim=1)),1).cpu().numpy()
    out=WORK/f'{sc}.npz'
    with out.with_suffix('.part').open('wb')as fp:
        np.savez(fp,stats=stats.numpy(),scalar=scalar)
    out.with_suffix('.part').replace(out)
    meta=dict(scene=sc,n=n,radius=radius,train=t.views,folds=[t.views[k::3]for k in range(3)],stats=digest(stats.numpy()),scalar=digest(scalar),
              initial=[digest(p.detach().cpu().numpy())for p in params],immutable=fixed,elapsed=time.monotonic()-clock,
              peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    (OUT/f'{sc}.json').write_text(json.dumps(meta,indent=2))
    print(sc,n,round(meta['elapsed'],2),round(meta['peak_mib']),round(meta['reserved_mib']),flush=True)
def collect(names):
    sc=next(iter(plan))
    t=Teacher6(sc);d=Path(t.cfg['project']);sys.path[:0]=[str(d),str(d/'libs')]
    S,driver=device()
    for sc in names:
        if (OUT/f'{sc}.json').exists()and(WORK/f'{sc}.npz').exists():continue
        with tempfile.TemporaryDirectory(dir=WORK)as directory:collect_one(sc,S,Path(directory))
        gc.collect();torch.cuda.empty_cache()

FEATURES=('alpha','log_scale','log_anisotropy','dc_norm','coverage','kish','mass',
          'geom_alignment','color_alignment','geom_pair','color_pair','geom_kish','color_kish',
          'geom_signal','color_signal','geom_peak','color_peak')
def stats(sc):
    with np.load(WORK/f'{sc}.npz')as a:
        meta=json.loads((OUT/f'{sc}.json').read_text())
        s,c=a['stats'],a['scalar']
        assert digest(s)==meta['stats'] and digest(c)==meta['scalar'] and meta['train']==plan[sc]['train']
        return torch.from_numpy(s),torch.from_numpy(c)
def gradmag(s):
    return torch.stack((s[:,:9].norm(dim=1),s[:,9:12].norm(dim=1)),1)
def features(a,constant,nviews):
    # Pair alignment removes the positive squared self-terms. Its untrained
    # counterpart is the fractional energy supported by distinct cameras.
    norm=gradmag(a)
    s1=a[:,12:14];s2=a[:,14:16]
    n=a[:,16];u=a[:,17];sq=a[:,18]
    q=(norm.square()-s2)
    align=norm/s1.clamp_min(1.e-20)
    pair=q/(s1.square()-s2).clamp_min(1.e-20)
    pair=torch.where((s1.square()-s2)>1.e-5*s2,pair,0.).clamp(-1,1)
    kish=s1.square()/s2.clamp_min(1.e-20)
    coverage=torch.stack((n/nviews,u.square()/sq.clamp_min(1.e-20)/nviews,torch.log1p(u)),1)
    signal=torch.log1p(1000*s1/u.clamp_min(1.e-8)[:,None])
    peak=torch.log1p(1000*s2.sqrt())
    data=torch.cat((constant,coverage,align,pair,kish/nviews,signal,peak),1)
    assert data.shape[1]==len(FEATURES) and torch.isfinite(data).all()
    return data,(q/norm.square().clamp_min(1.e-20)).clamp(0,1)

def supervised(sc,impact=False):
    s,c=stats(sc)
    chunks=[]
    rng=np.random.default_rng(808)
    for held in range(3):
        rest=[i for i in range(3)if i!=held]
        a=s[rest[0]]+s[rest[1]];b=s[held]
        valid=((gradmag(a)>0)&(gradmag(b)>0)).all(1)
        ids=torch.where(valid)[0].numpy()
        # Each scene and each held fold has the same cap. No pixel or
        # per-object labels and no scene identifier enter the regressor.
        ids=rng.choice(ids,min(8192,len(ids)),replace=False)
        a=a[ids];b=b[ids]
        product=a[:,:12]*b[:,:12]
        dot=torch.stack((product[:,:9].sum(1),product[:,9:].sum(1)),1)
        target=(dot/(gradmag(a)*gradmag(b)).clamp_min(1.e-20)).clamp(-1,1)
        x,prior=features(a,c[ids],10)
        magnitude=(gradmag(a)*gradmag(b)).sqrt()
        # Equal total weight per scene and fold, bounded influence from
        # extreme gradients. Scalar weighting is fitted to training views only.
        w=torch.log1p(magnitude/magnitude.mean(0).clamp_min(1.e-12))
        w=w/w.mean(0).clamp_min(1.e-12)
        chunks.append((x,target,prior,w) if impact else (x,target,prior))
    return tuple(torch.cat(k)for k in zip(*chunks))
def group(sc):
    return 'room_lounge' if sc in ('room','lounge')else sc
def train_fn(scenes,data):
    import torch.nn as nn
    x,y,prior=[torch.cat([data[sc][k]for sc in scenes])for k in range(3)]
    weight=torch.cat([data[sc][3]for sc in scenes]) if len(data[scenes[0]])==4 else None
    mean=x.mean(0);std=x.std(0).clamp_min(1.e-5)
    z=(x-mean)/std
    torch.manual_seed(808)
    net=nn.Sequential(nn.Linear(len(FEATURES),24),nn.SiLU(),nn.Linear(24,2),nn.Tanh())
    opt=torch.optim.AdamW(net.parameters(),lr=.006)
    for epoch in range(12):
        opt.param_groups[0]['lr']=.006*(.1+.9*np.cos(np.pi*epoch/24)**2)
        for ix in torch.randperm(len(x)).split(2048):
            error=(net(z[ix])-y[ix]).square()
            loss=error.mean() if weight is None else (weight[ix]*error).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    net.eval().requires_grad_(False)
    return mean,std,y.mean(0),net
def write_npz(path,**args):
    with path.with_suffix('.part').open('wb')as f:np.savez_compressed(f,**args)
    path.with_suffix('.part').replace(path)
def compute(sc,folder,model,train,val):
    mean,std,intercept,net=model
    x,y,base=val
    pred=net((x-mean)/std)
    row=dict(scene=sc,group=folder,trained_on=','.join(train),samples=len(x),params=sum(p.numel()for p in net.parameters()))
    for k,label in enumerate(('geom','color')):
        for key,f in (('intercept',intercept.expand_as(y)),('analytic',base),('learned',pred)):
            row[label+'_'+key+'_mse']=float((y[:,k]-f[:,k]).square().mean())
            row[label+'_'+key+'_projected_mse']=float((y[:,k]-f[:,k].clamp(0,1)).square().mean())
    s,c=stats(sc);a=s.sum(0)
    x,prior=features(a,c,15)
    start=time.monotonic()
    score=net((x-mean)/std).clamp(0,1)
    score=torch.where(gradmag(a)>0,score,0.)
    row['forward_ms']=(time.monotonic()-start)*1000
    assert torch.isfinite(score).all()
    def quantize(x):return x.numpy().astype('f2')
    write_npz(OUT/f'updates/{sc}.npz',learned=quantize(score),analytic=quantize(prior),
              constant=quantize(intercept.clamp(0,1)),scene=sc,model=folder)
    for k,key in enumerate(('geom','color')):
        row[key+'_agreement']=float(prior[:,k].mean())
        row[key+'_weight']=float(score[:,k].mean())
        row[key+'_held_signed_mean']=float(y[:,k].mean())
    print(sc,row['geom_weight'],row['color_weight'],row['forward_ms'],flush=True)
    return row

def fit():
    torch.set_num_threads(2)
    data={sc:supervised(sc)for sc in plan};rows=[]
    for folder in dict.fromkeys(group(sc)for sc in plan):
        train=[sc for sc in plan if group(sc)!=folder]
        test=[sc for sc in plan if group(sc)==folder]
        model=train_fn(train,data)
        mean,std,intercept,net=model
        write_npz(OUT/f'models/{folder}.npz',mean=mean.numpy(),std=std.numpy(),intercept=intercept.numpy(),
                  W=net[0].weight.numpy(),b=net[0].bias.numpy(),V=net[2].weight.numpy(),bias=net[2].bias.numpy(),
                  train=train,features=FEATURES,validation=test)
        for sc in test:
            assert sc not in train
            rows.append(compute(sc,folder,model,train,data[sc]))
        write(ROOT/'metrics/ff8_fit.csv',rows)
    assert len(rows)==8

ARMS=('v5','rgb','constant','analytic','ff_geom','ff_dc','ff_joint')
EXTRA=('wiener','impact')
def weights(sc,key):
    n=plan[sc]['n']
    suffix='_risk' if key in EXTRA else ''
    with np.load(OUT/f'updates/{sc}{suffix}.npz')as f:
        assert f['scene'].item()==sc and f['model'].item()==group(sc)
        matrix=f['learned' if key.startswith('ff_') else key].astype('f4')
    if key=='constant':matrix=np.tile(matrix,(n,1))
    if key=='ff_geom':matrix[:,1]=0.
    if key=='ff_dc':matrix[:,0]=0.
    assert matrix.shape==(n,2) and matrix.min()>=0 and matrix.max()<=1
    return matrix

def proposal(sc):
    with np.load(TMP/f'geo/rgb/{sc}.npz',allow_pickle=False)as a:
        data=[a[k] for k in KEYS]
    checks=read(ROOT/f'render/runs/rgb/{sc}_checks.csv')[0]
    meta=json.loads((OUT/f'{sc}.json').read_text())
    assert int(checks['steps'])==180 and int(checks['train'])==15 and abs(meta['radius']-float(checks['scale']))<1.e-5
    order=sum([u.permutation(plan[sc]['train']).tolist()for u in [np.random.default_rng(24)] for _ in range(12)],[])
    assert digest(np.asarray(order,'i4'))==checks['order_sha256']
    assert not set(order)&set(plan[sc]['test'])
    return data

def apply(sc,initial,rgb,mode='ff_joint'):
    """CPU arrays in calibrated V5 and geometry-rgb order, [xyz, logscale, quaternion, DC].
    Receives the original endpoints and reloads the quantized per-Gaussian gate.
    """
    if mode=='v5':return initial
    if mode=='rgb':return rgb
    w=weights(sc,mode)
    return [x+w[:,int(k==3)].reshape((-1,)+(1,)*(x.ndim-1))*(y-x)
            for k,(x,y)in enumerate(zip(initial,rgb))]

@torch.no_grad()
def eval_one(sc,S,td,arms=ARMS):
    from utils.training import ssim
    from torch.nn.functional import normalize,avg_pool2d
    torch.cuda.reset_peak_memory_stats()
    t,r=boot(sc,td,S);m=r.m;fixed=invariant(m)
    original=[a.detach().cpu().numpy() for a in parameters(m)]
    meta=json.loads((OUT/f'{sc}.json').read_text())
    assert [digest(x)for x in original]==meta['initial'] and fixed==meta['immutable']
    proposed=proposal(sc)
    assert all(x.dtype==y.dtype==np.float32 and x.shape==y.shape for x,y in zip(original,proposed))
    assert np.min((original[2]*proposed[2]).sum(1))>0
    expected={int(a['view']):a for a in read(ROOT/f'render/runs/rgb/{sc}_views.csv')}
    rows=[]
    for i in plan[sc]['test']:
        assert i not in t.views
        out=OUT/f'figures/{sc}/{i}'
        out.mkdir(parents=True,exist_ok=True)
        for arm in arms:
            fields=apply(sc,original,proposed,arm)
            for src,param in zip(fields,parameters(m)):
                param.copy_(torch.from_numpy(src))
            gt,pkg=image_view(r,i)
            x=pkg['render'].clamp(0,1);alpha=pkg['rend_alpha']
            if arm=='v5':
                # A fixed broad-support proxy from V5 only, independent of RGB and
                # every candidate. Top quartile of 21x21 opacity-weighted normal
                # concentration among >=50% covered pixels.
                unit=normalize(pkg['rend_normal'],dim=0)
                strength=avg_pool2d(unit*alpha,21,stride=1,padding=10,count_include_pad=False).norm(dim=0)
                valid=alpha[0]>=.5
                region=valid&(strength>=torch.quantile(strength[valid],.75))
                save_im(out/'support.png',region.float()[None].expand(3,-1,-1))
                save_im(out/'reference.png',gt)
                del strength,unit,valid
            err=x-gt
            rgn=err[:,region]
            row=dict(scene=sc,method=arm,view=i,
                     psnr=float(-10*torch.log10(err.square().mean())),ssim=float(ssim(x,gt)),
                     mae=float(err.abs().mean()),edge=float(.5*(err.diff(dim=1).abs().mean()+err.diff(dim=2).abs().mean())),
                     coverage=float((alpha>=.5).float().mean()),alpha_sha256=digest(alpha.cpu().numpy()),
                     coherent_fraction=float(region.float().mean()),coherent_psnr=float(-10*torch.log10(rgn.square().mean())),
                     coherent_mae=float(rgn.abs().mean()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                     reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            if arm in ('v5','rgb'):
                prefix='start_'if arm=='v5'else 'end_'
                ref=expected[i]
                assert ref[prefix+'alpha_sha256']==row['alpha_sha256'],(sc,i,arm)
                assert all(abs(float(ref[prefix+a])-row[a])<2.e-5 for a in ['psnr','ssim','mae','edge'])
            if arm in ('v5','rgb','analytic','ff_joint','wiener','impact'):
                save_im(out/f'{arm}.png',x)
            rows.append(row)
            del pkg,gt,x,alpha,rgn,err,fields
        del region
    assert fixed==invariant(m)
    print(sc,[(a,round(np.mean([r['psnr']for r in rows if r['method']==a]),4))for a in arms],flush=True)
    suffix='_risk' if 'impact' in arms else ''
    write(OUT/f'{sc}{suffix}_views.csv',rows)
    meta.update(rgb_hashes=[digest(x)for x in proposed],updated=[digest(x)for x in apply(sc,original,proposed)],
                held=plan[sc]['test'],feature_frozen=True,topology_frozen=True)
    (OUT/f'{sc}.json').write_text(json.dumps(meta,indent=2))
    return rows
def evaluate():
    proof=read(ROOT/'metrics/ff8_fit.csv')
    assert len(proof)==8 and all((OUT/f'updates/{sc}.npz').is_file()for sc in plan)
    t=Teacher6(next(iter(plan)));project=Path(t.cfg['project'])
    sys.path[:0]=[str(project),str(project/'libs')]
    S,driver=device()
    rows=[]
    for sc in plan:
        with tempfile.TemporaryDirectory(dir=WORK)as folder:rows.extend(eval_one(sc,S,Path(folder)))
        gc.collect();torch.cuda.empty_cache()
    assert len(rows)==18*len(ARMS)
    write(ROOT/'metrics/ff8_views.csv',rows)
    summary()
def summary():
    rows=read(ROOT/'metrics/ff8_views.csv')
    results=[]
    for name in ('scene_mean','view_mean',*plan):
        for arm in dict.fromkeys(x['method']for x in rows):
            a=[r for r in rows if r['method']==arm and (r['scene']==name or name not in plan)]
            out=dict(group=name,method=arm,views=len(a))
            for metric in ('psnr','ssim','mae','edge','coverage','coherent_psnr','coherent_mae'):
                vals=[np.mean([float(r[metric])for r in a if r['scene']==s])for s in plan] if name=='scene_mean'else [float(r[metric])for r in a]
                out[metric]=float(np.mean(vals))
            results.append(out)
            if name in ('garden','scene_mean','view_mean'):print(name,arm,*[round(out[k],6)for k in ('psnr','ssim','mae','edge','coherent_psnr')])
    write(ROOT/'metrics/ff8_summary.csv',results)
if __name__=='__main__':
    action=sys.argv[1]
    if action=='collect':collect(sys.argv[2:]or plan)
    elif action=='fit':fit()
    elif action=='evaluate':evaluate()
    elif action=='summary':summary()
    else:raise ValueError('collect | fit | evaluate | summary')
