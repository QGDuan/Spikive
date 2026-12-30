"""Frozen-feature scan97 continuation: evaluate fixed 3D IDs without learning from them.
No model files are touched. Main and teacher scenes, images, features, click IDs,
and projection counts are checked before reporting the controlled difference.
"""
import ast,math,time,io
from history14 import *
from render9_backend import overlay
from utils.training import _ssim,create_window
from torch.nn.functional import interpolate
from PIL import Image
from cache11_bilinear import decode
root=RUN/'rbf/long/recovered/scan97'
v10=OUT/'gsn-v10'
# Reuse archived pure functions without its main script's hard-coded temp path.
def import_pure(path,names):
    nodes=[s for s in ast.parse(path.read_text()).body if isinstance(s,ast.FunctionDef) and s.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(nodes,type_ignores=[]),str(path),'exec'),globals())
import_pure(v10/'code/r10_train.py',['direction','step','order_of','get_params','loadp'])
import_pure(v10/'code/r10_guard.py',['calibrate'])
safe=os.getenv('CONT14_CORRECT')=='1'
def gt(R,i):return R.frames[i]
def file_digest(h,x):
    sha=hashlib.sha256(h);sha.update(np.ascontiguousarray(x));return sha.hexdigest()
base=SimpleNamespace(sha=lambda a:digest(a),write_csv=write,write_file=lambda p,b:p.write_bytes(b),file_digest=file_digest)

def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def sam1_maps(teachers):
    result={}
    refs={int(r['view']):r['output'] for r in read(OUT/'gsn-v11/metrics/a11_pixels.csv')if r['scene']=='scan97'}
    for v in teachers:
        src=root/f'semantics/{v:04d}.sam11.npz'
        z=torch.load(io.BytesIO(decode(src)),map_location='cpu',weights_only=True)
        assert z.shape==(32,644,862) and digest(z.numpy())==refs[v]
        result[v]=z.cuda()
    return result
def sam2_maps(teachers):
    result={}
    for v in teachers:
        src=Path(os.environ['T'])/f'sam2_grids/{v}.npz'
        with np.load(src) as a:
            z=torch.from_numpy(a['z'].copy())
            assert a['sha'].item()==digest(z.numpy()) and z.shape==(32,256,256)
        result[v]=interpolate(z[None].cuda(),size=(644,862),mode='bilinear',align_corners=False)[0].contiguous()
    return result
def run(t,steps=2000):
    driver=setup_device()
    torch.cuda.set_per_process_memory_fraction(6200*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_interop_threads(1)
    assert t in ('sam1','sam2')
    src=V/f'ply/scan97/{t}.ply'
    meta=json.loads(src.with_suffix('.json').read_text())
    assert hashlib.sha256(src.read_bytes()).hexdigest()==meta['ply_sha']
    m=from_ply(src,3)
    params=get_params(m)
    npts=len(m._xyz)
    assert npts==meta['n']==175112 and not m._semantic.requires_grad
    assert digest(m._semantic.cpu().numpy())==meta['feature_sha']
    for j,p in enumerate(params):p.requires_grad_(j<5)
    kernel=overlay();pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda');zeros=torch.zeros((32,644,862),device='cuda')
    colors=torch.zeros(npts,3,device='cuda')
    cams=read_cameras_binary(root/'cameras.bin'); poses=read_images_binary(root/'images.bin')
    photos={int(r['view']):r for r in read(v10/'metrics/r10_photos.csv')if r['scene']=='scan97'}
    train=sorted(v for v,r in photos.items()if r['hold']=='0')
    held=sorted(set(photos)-set(train)); teachers=sorted(v for v in train if photos[v]['teacher']=='1')
    assert (len(train),len(held),len(teachers))==(43,6,15)
    assert set(held)=={23,43,1,14,13,37}and not set(held)&set(teachers)
    gt={};cam={}
    for image in poses.values():
        v=int(Path(image.name).stem);c=cams[image.camera_id]
        assert (c.width,c.height)==(862,644)
        rgb=np.asarray(Image.open(root/'images_undistorted'/image.name).convert('RGB'),dtype='u1')
        assert digest(rgb)==photos[v]['sha']
        gt[v]=torch.tensor(rgb,device='cuda').permute(2,0,1).contiguous().float().div_(255)
        cam[v]=mkcam(root,(image.name,c.width,c.height,c.params,image.qvec2rotmat(),image.tvec))
        cam[v]._semantic_cpu=zeros
    centers=torch.stack([cam[i].camera_center for i in teachers])
    radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    rates=[1.6e-6*radius,5.e-4,1.e-4,.000625,.0025]
    opt=torch.optim.Adam([dict(params=[q],lr=rate)for q,rate in zip(params,rates)],eps=1e-10,fused=True)
    window=create_window(11,3).cuda()
    order=order_of(train,steps,2640)
    evidence=next(r for r in read(v10/'metrics/r10_evidence.csv')if r['scene']=='scan97' and r['method']==t)
    assert digest(np.array(order_of(train,1200,1440),'<i4'))==evidence['order_sha']
    grids=sam1_maps(teachers) if t=='sam1' else sam2_maps(teachers)
    addr=('safe_' if safe else '')+t
    if safe:
        temp=Path(os.environ['T'])/('guard_'+t)
        temp.mkdir(parents=True,exist_ok=True)
        head=src.read_bytes()[:meta['header']]
        arr=np.memmap(src,dtype='<f4',mode='r',offset=len(head),shape=(npts,110))
        assert file_digest(head,arr)==meta['ply_sha']
        R=SimpleNamespace(render=render,frames=gt,camera=cam.__getitem__,m=m,pipe=pipe,bg=bg)
        calibrate('scan97',R,head,arr,train,held,temp,temp)
        assert digest(m._semantic.cpu().numpy())==meta['feature_sha']
        meta_safe=json.loads((temp/'reliability.json').read_text())
        assert meta_safe['base']==meta['ply_sha']
        (HERE/f'continue14_{addr}_gate.json').write_text(json.dumps(meta_safe,indent=2))
        g=torch.tensor(np.load(temp/'reliability.npy'),device='cuda')
        for j,p in enumerate(params):p.requires_grad_(j<5)
        anchor=[p.detach().clone()for p in params[:5]]
        print('reliability',float(g.mean()),'frozen',meta['feature_sha'],flush=True)
    print('ready',t,len(train),len(grids),held,rates,flush=True)
    fixed=V/f'metrics/p11_ids/scan97_{t}_W13.npz'
    ids=np.load(fixed)['ids']
    colors[torch.tensor(ids,device='cuda',dtype=torch.long)]=1
    ref={int(r['view']):r for r in read(HERE/'history14_raw.csv')if r['scene']=='scan97' and r['method']=='W13_'+t}
    prior={int(r['view']):r for r in read(v10/f'render/scan97/safe_{t}_views.csv')}
    curve=[];rows=[];log=[]
    start=time.monotonic();sem_steps=0
    @torch.no_grad()
    def checkpoint(k):
        assert digest(m._semantic.cpu().numpy())==meta['feature_sha'] and not m._semantic.requires_grad
        assert len(m._xyz)==npts and m._semantic.grad is None
        vals=[]
        for v in held+train:
            c=cam[v];c._semantic_cuda_cache=zeros
            out=render(c,m,pipe,bg)
            rgb=out['render'].clamp(0,1)
            psnr=float(-10*torch.log10((rgb-gt[v]).square().mean()))
            ssim=float(_ssim(rgb,gt[v],window,11,3))
            if not k and v in held:assert abs(psnr-float(prior[v]['psnr']))<1e-4,(v,psnr,prior[v]['psnr'])
            rec=dict(teacher=t,step=k,view=v,split='hold' if v in held else 'train',psnr=psnr,ssim=ssim)
            if v in ref:
                mask=(render(c,m,pipe,bg,override_color=colors)['render'][0]>=.5).cpu().numpy()
                with np.load(RUN/f'rbf/evaluation/scan97_0_{v}.npz')as a:tar=a['gt'].astype(bool)
                e=edges(tar)
                rec.update(metrics(mask,tar,[*e,widen(e[0])]))
                if not k:assert abs(rec['iou']-float(ref[v]['iou']))<1e-10
                np.savez_compressed(Path(os.environ['T'])/f'cont_{addr}_{k}_{v}.npz',pred=mask)
            vals.append(rec);c._semantic_cuda_cache=None
        def mu(name,s='hold'):
            return float(np.mean([r[name]for r in vals if r['split']==s and name in r]))
        sha=meta['feature_sha']
        entry=dict(teacher=t,step=k,semantic_steps=sem_steps,train_psnr=mu('psnr','train'),held_psnr=mu('psnr'),held_ssim=mu('ssim'),**{a:mu(a)for a in ('iou','precision','recall','biou2','biou02','boundary_f2','edge_len','components')},n=npts,selected=len(ids),feature_sha=sha,selection_sha=digest(ids),time_s=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_reserved()/2**20)
        curve.append(entry);rows.extend(vals)
        print('checkpoint',t,k,*(round(entry[a],5)for a in ('train_psnr','held_psnr','held_ssim','iou','biou02','boundary_f2','time_s','peak_MiB')),flush=True)
        write(HERE/f'continue14_{addr}.csv',curve)
        write(HERE/f'continue14_{addr}_views.csv',sorted(rows,key=lambda r:-len(r)))
    @torch.no_grad()
    def report(k):
        if not safe:
            checkpoint(k)
            return
        candidate=[p.detach().clone()for p in params[:5]]
        for p,q,a in zip(params,candidate,anchor):
            p.copy_(a+g.view(-1,*(1,)*(p.ndim-1))*(q-a))
        checkpoint(k)
        for p,q in zip(params,candidate):p.copy_(q)
    report(0)
    for n,v in enumerate(order):
        ratio=.1+.9*math.cos(.5*math.pi*n/steps)**2
        for group,rate in zip(opt.param_groups,rates):group['lr']=rate*ratio
        opt.zero_grad(set_to_none=True)
        c=cam[v];target=gt[v];c._semantic_cuda_cache=grids.get(v,zeros)
        out=kernel(c,m,pipe,bg);c._semantic_cuda_cache=None
        y=out['render'];err=y-target
        loss=.8*(err.square()+(4./255)**2).sqrt().mean()+.2*(1-_ssim(y,target,window,11,3))
        if v in grids:
            sem=direction(out['frozen_render'],grids[v])
            gs=torch.autograd.grad(sem,params[:3],retain_graph=True)
        loss.backward();opt.step()
        if v in grids:
            with torch.no_grad():
                for j,(p,s) in enumerate(zip(params,gs)):step(opt,p,s,n,j,False)
            del gs,sem;sem_steps+=1
        if n==0 or (n+1)%100==0:
            entry=dict(step=n+1,view=v,loss=float(loss.detach()),elapsed=time.monotonic()-start,semantic_steps=sem_steps)
            log.append(entry);print(entry,flush=True);write(HERE/f'continue14_{addr}_trace.csv',log)
        del loss,out,y,err
        if n+1 in (100,250,500,1000,1500,2000):report(n+1)
    assert hashlib.sha256(src.read_bytes()).hexdigest()==meta['ply_sha']
if __name__=='__main__':run(sys.argv[1])
