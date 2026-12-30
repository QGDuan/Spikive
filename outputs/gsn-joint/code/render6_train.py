"""Frozen-geometry appearance calibration. Cameras selected before any scoring."""
import os,sys,json,hashlib,csv,tempfile,time,zipfile,argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from teacher6 import Teacher6,ROOT,BASE
from archive5 import rebuild
from render6_apply import digest,apply
WORK=Path('/dev/shm/gsn6/render')
OUT=ROOT/'render'
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def photo_tensor(base,name):
    with Image.open(base/'images_undistorted'/name)as im:
        rgb=np.asarray(im.convert('RGB'),dtype='f4')/255
    return torch.from_numpy(rgb).permute(2,0,1).contiguous().cuda()
def split(teacher,R):
    avail=sorted([i for i,v in R.v.items()if (R.c['workspace']/'images_undistorted'/v[0]).is_file()])
    registered=set(avail)
    hold=list(teacher.meta['eval_views'])
    candidates=sorted(registered-set(hold)-set(teacher.views))
    k=min(len(candidates),max(0,6-len(hold)))
    if k:
        ids=((np.arange(k)+.5)*len(candidates)/k).astype('i4')
        hold.extend(candidates[i]for i in ids)
    train=sorted(registered-set(hold))
    assert set(hold).isdisjoint(teacher.views) and set(train).isdisjoint(hold) and len(hold)+len(train)==len(registered)
    return train,hold
def save_im(path,x):
    b=np.rint(x.detach().permute(1,2,0).cpu().numpy()*255).clip(0,255).astype('u1')
    Image.fromarray(b).save(path,compress_level=2)
def process(sc,temp,mode,steps,cold=None):
    t0=time.perf_counter()
    t=Teacher6(sc)
    project=Path(t.cfg['project']);sys.path[:0]=[str(project),str(project/'libs')]
    import score_rbf as S
    driver=S.setup_device()
    torch.cuda.set_per_process_memory_fraction(.21)
    from utils.training import ssim
    if cold:
        from input5_geometry import workspace
        t.cfg['workspace']=str(workspace(sc))
        raw=Path(f'/dev/shm/gsn6/inputs/{sc}_{cold}.ply').read_bytes()
        t.n=(len(raw)-raw.index(b'end_header\n')-11)//440
    else:
        with zipfile.ZipFile(t.path)as z:raw=rebuild(z)
    points=np.frombuffer(raw,dtype='<f4',offset=raw.index(b'end_header\n')+11).reshape(t.n,110).copy()
    ply=temp/'geometry.ply';ply.write_bytes(raw);del raw
    (temp/'config.json').write_text(json.dumps(dict(t.cfg,model=str(ply))))
    R=S.Renderer(temp);m=R.m
    import non_diff_mechanism
    assert str(project)in non_diff_mechanism._C.__file__
    assert m.active_sh_degree==3 and m._xyz.is_cuda
    if not cold:
        with np.load(BASE/'models'/f'aligned_dc_relief_{sc}.npz')as f:points[:,6:9]=f['dc'].reshape(-1,3)
    else:
        t.meta['feature_sha256']=digest(points[:,61:93])
    original=digest(points)
    with torch.no_grad():m._features_dc.copy_(torch.from_numpy(points[:,6:9].copy())[:,None,:])
    if not cold:
        train,hold=split(t,R)
    else:
        selected=json.loads((ROOT/f'input/{sc}.json').read_text())
        train,hold=[sorted(map(int,selected[k]))for k in ('train','held')]
        assert not set(train)&set(hold) and set(train+hold)<=set(R.v) and len(train+hold)==selected["registered"]
        t.meta['eval_views']=hold
    print(sc,mode,'n',t.n,'train',len(train),'test',hold,'CUDA',torch.cuda.get_device_name(),flush=True)
    rng=np.random.default_rng(275)
    order=sum([rng.permutation(train).tolist()for _ in range(1+steps//len(train))],[])[:steps]
    assert set(order)<=set(train) and not set(order)&set(hold)
    base_dc=m._features_dc.detach().clone();base_hi=m._features_rest.detach().clone()
    fixed=[m._xyz,m._rotation,m._scaling,m._opacity,m._semantic,m._snn_sh_weights,m._snn_thresholds]
    unchanged=[x.detach().clone()for x in fixed]
    assert digest(m._semantic.cpu().numpy())==t.meta['feature_sha256']
    # No teacher semantic is needed for an RGB-only update. Use the renderer's neutral buffer.
    blank=torch.zeros(32*max(R.v[i][1]*R.v[i][2] for i in train+hold),device="cuda")
    def project_view(i):
        cam=R.camera(i)
        cam._semantic_cuda_cache=blank[:cam._semantic_cpu.numel()].view_as(cam._semantic_cpu)
        return R.render(cam,m,R.pipe,R.bg)
    a_hash={};rows=[];sample=hold[0]
    out=WORK/'runs'/mode/sc;out.mkdir(parents=True,exist_ok=True)
    # Evaluation images are read for scoring only. No early stopping or camera fitted test exposures.
    @torch.no_grad()
    def evaluate(when,views,subset):
        result=[]
        for i in views:
            gt=photo_tensor(R.c['workspace'],R.v[i][0])
            pkg=project_view(i);z=pkg['render'].clamp(0,1);alpha=pkg['rend_alpha']
            assert z.shape==gt.shape
            k=digest(alpha.cpu().numpy())
            if i in a_hash:assert a_hash[i]==k
            a_hash[i]=k
            err=z-gt
            q=dict(scene=sc,method=when,subset=subset,view=i,psnr=float(-10*torch.log10(err.square().mean())),
              ssim=float(ssim(z,gt)),mae=float(err.abs().mean()),edge=float(.5*(torch.diff(err,dim=1).abs().mean()+torch.diff(err,dim=2).abs().mean())),
              alpha=float(alpha.mean()),alpha_sha256=k)
            result.append(q)
            if i==sample:
                if when=='v5':save_im(out/'reference.png',gt)
                save_im(out/(when+'.png'),z)
                save_im(out/(when+'_residual.png'),err.abs()*6)
        rows.extend(result)
        print(sc,mode,when,subset,'psnr',np.mean([x['psnr']for x in result]),'ssim',np.mean([x['ssim']for x in result]),flush=True)
    # Objective on the original, immutable pixels of unmodified registered cameras.
    gt={i:photo_tensor(R.c['workspace'],R.v[i][0])for i in train}
    # Training and evaluation share just the renderer and calibrated geometry.
    if mode=='direction':
        from render6_direction import prior
        baseline=WORK/'runs/profile'/sc
        ref=json.loads((baseline/'verify.json').read_text())
        assert ref['held']==hold and ref['train']==train and ref['original']==original and ref['order']==order
        torch.cuda.synchronize();start=time.perf_counter()
        options,diag=prior(sc,gt,project_view,ssim,m,R,baseline)
        torch.cuda.synchronize();fit_seconds=time.perf_counter()-start
        del gt
        a_hash.update({int(r['view']):r['alpha_sha256']for r in csv.DictReader((baseline/'views.csv').open(encoding='utf-8-sig'))})
        for key,value in options.items():
            where=WORK/'runs'/key/sc;where.mkdir(exist_ok=True,parents=True)
            delta=value.detach().half().cpu().numpy()
            np.savez_compressed(where/(sc+'.npz'),delta=delta,original=original,scene=sc,checksum=digest(delta))
            q=apply(sc,points.copy(),where)
            with torch.no_grad():
                m._features_dc.copy_(torch.from_numpy(q[:,6:9].copy())[:,None,:])
                hi=torch.from_numpy(q[:,9:54].copy().reshape(-1,3,15)).transpose(1,2).cuda()
                m._features_rest.copy_(hi)
            assert torch.equal(m._features_rest[:,3:],base_hi[:,3:])
            assert all(a.grad is None and torch.equal(a,b)for a,b in zip(fixed,unchanged))
            evaluate(key,hold,'held')
            evaluate(key,train,'train')
            for suffix in ('.png','_residual.png'):(out/(key+suffix)).replace(where/(key+suffix))
            write(where/'views.csv',[r for r in rows if r['method']==key])
            record=dict(ref,mode=key,update_sha256=digest(delta),source_delta_sha256=ref['update_sha256'],diagnostic=diag,
                        extra_fit_seconds=fit_seconds,extra_calibration_views=len(train))
            (where/'verify.json').write_text(json.dumps(record,indent=2))
        print(sc,'direction',diag,flush=True)
        (out/'verify.json').write_text(json.dumps(dict(steps=steps,scene=sc,diag=diag),indent=2))
        return
    evaluate('v5',hold,'held')
    evaluate('v5',train,'train')
    torch.cuda.synchronize()
    tstart=time.perf_counter()
    m._features_dc.requires_grad_(True)
    # Track first-order corrections only. Higher-order terms are constants.
    first=torch.nn.Parameter(base_hi[:,:3].clone())
    opt=torch.optim.Adam([{'params':[m._features_dc],'lr':.00025 if mode=='dc' else .0015},
                          {'params':[first],'lr':.00045}],eps=1.e-10)
    records=[]
    if mode!='dc':del m._parameters['_features_rest']
    for step,i in enumerate(order,1):
        if mode!='dc':
            m._features_rest=torch.cat([first,base_hi[:,3:]],dim=1)
            frac=(step-1)/steps
            for group,lr in zip(opt.param_groups,[.0015,.00045]):
                group['lr']=lr*(.1+.9*np.cos(.5*np.pi*frac)**2)
        opt.zero_grad(set_to_none=True)
        pkg=project_view(i);x=pkg['render'];target=gt[i]
        if mode=='dc':
            gain=torch.ones(3,1,1,device='cuda')
            loss=.8*(x-target).abs().mean()+.2*(1-ssim(x,target))
        else:
            # Approximate profile likelihood. Estimate small nuisance RGB gains from one training image.
            # A unit gain carries as much weight as the full image, keeping the radiance scale identifiable.
            with torch.no_grad():
                a=x.detach().clamp(0,1);g=(a*a).mean((1,2),keepdim=True)
                gain=1+((target-a)*a).mean((1,2),keepdim=True)/(2*g+1.e-8)
                if mode=='plain':gain.fill_(1.)
            pred=x*gain
            # Pseudo-Huber on normalized RGB. A residual of ~8 display codes transitions to L1.
            residual=pred-target
            loss=.8*(residual.square()+(8./255)**2).sqrt().mean()+.2*(1-ssim(pred,target))
        loss.backward()
        opt.step()
        if step==1 or step%30==0 or step==steps:
            records.append(dict(step=step,cam=i,loss=float(loss.detach()),gain=gain.view(-1).tolist()))
        del pkg,loss,x
    torch.cuda.synchronize()
    train_s=time.perf_counter()-tstart
    assert all(a.grad is None and torch.equal(a,b)for a,b in zip(fixed,unchanged))
    with torch.no_grad():
        delta=torch.cat((m._features_dc-base_dc,first-base_hi[:,:3]),1).half().cpu().numpy()
        assert np.isfinite(delta).all() and np.any(delta)
        target_path=out/(sc+'.npz')
        np.savez_compressed(target_path,delta=delta,original=original,scene=sc,checksum=digest(delta))
        # Score a reload of the exact quantized update that will be distributed.
        apply(sc,points,out)
        m._features_dc.copy_(torch.from_numpy(points[:,6:9].copy())[:,None,:])
        hi=torch.from_numpy(points[:,9:54].copy().reshape(-1,3,15)).transpose(1,2).cuda()
        if mode=='dc':m._features_rest.copy_(hi)
        else:m._features_rest=hi
        assert torch.equal(m._features_rest[:,3:],base_hi[:,3:])
        assert digest(points[:,61:93])==t.meta['feature_sha256']
        del gt
    evaluate(mode,hold,'held')
    evaluate(mode,train,'train')
    write(out/'views.csv',rows)
    meta=dict(scene=sc,mode=mode,steps=steps,train=train,held=hold,source_eval=t.meta['eval_views'],original=original,
      feature_sha256=t.meta['feature_sha256'],update_sha256=digest(delta),order=order,train_s=train_s,elapsed_s=time.perf_counter()-t0,
      cuda=torch.cuda.get_device_name(),readout='RGB only',geometry_equal=True,semantic_equal=True,alpha_equal=True,
      max_memory=torch.cuda.max_memory_reserved(),example=sample,trace=records)
    (out/'verify.json').write_text(json.dumps(meta,indent=2))
    print(sc,mode,'training_seconds',train_s,'seconds',meta['elapsed_s'],'MB',meta['max_memory']/2**20,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('scene');ap.add_argument('mode',choices=['dc','profile','plain','direction'])
    ap.add_argument('--steps',type=int,default=240)
    ap.add_argument('--cold',choices=['input','raw'])
    args=ap.parse_args()
    if args.cold:WORK=Path('/dev/shm/gsn6/cold_light')/args.cold
    WORK.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK)as td:process(args.scene,Path(td),args.mode,args.steps,args.cold)
