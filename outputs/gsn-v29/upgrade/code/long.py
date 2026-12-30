"""Extend all D26 scenes from 2,000 through 3,536 and 5,500 to 8,000.
One schedule, no checkpoint selection by scene. Keep ID, XYZ and feature immutable."""
from reconstruct import *
from fast import fast
def fit(s,cfg):
    root=U/'fields'/s;dest=U/'long'/s
    if (dest/'metrics.json').exists():return
    while not (root/'metrics.json').is_file():time.sleep(1.)
    dest.mkdir(exist_ok=True,parents=True)
    init=read(root/'metrics.json');p,cams=read_plan(s)
    vs=cfg['train'];held=p['held']
    assert p['steps']==2000 and init['steps']==[512,1024] and init['train']==vs
    assert not set(vs)&set(held+cfg['unused'])
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    m=Scene(root/'sam2.ply')
    frames=calibrated(s,cams,p,vs)
    settings=[{i:setting(cams[i]if stage==0 else frames[i][2],3)for i in vs}for stage in range(2)]
    tensors=[{i:image(frames[i][stage]) for i in vs} for stage in range(2)]
    calib={i:frames[i][2]['size'] for i in vs}
    del frames
    rates=[(m.dc,.003),(m.rest,.00018),(m.op,.025),(m.radius,.0035),(m.quat,.0008)]
    opt=torch.optim.Adam([dict(params=[v],lr=lr) for v,lr in rates],eps=1.e-15,fused=True)
    rng=np.random.default_rng(29130);n=8000-3536
    schedule=np.concatenate([rng.permutation(vs)for _ in range(n//len(vs)+1)])[:n]
    logs=[];timing=0
    for step,i in enumerate(schedule,1):
        if step in (1,1965):t0=time.monotonic()
        count=3536+step
        stage=int(step%4!=0)
        gt=tensors[stage][i]
        for group,(_,lr) in zip(opt.param_groups,rates):
            group['lr']=lr*(.06+.94*.5*(1.+math.cos(math.pi*step/n)))
        opt.zero_grad(set_to_none=True)
        pred,_=fast(m,settings[stage][i])
        l1=(pred-gt).abs().mean()
        a,b=(F.avg_pool2d(pred,2),F.avg_pool2d(gt,2)) if stage else (pred,gt)
        loss=.8*l1+.2*(1-ssim(a,b))
        loss.backward();opt.step()
        if step%512==0 or count in (5500,8000):
            rec=dict(step=count,loss=float(loss.detach()),l1=float(l1.detach()),elapsed_s=timing+time.monotonic()-t0)
            assert math.isfinite(rec['loss'])
            logs.append(rec)
        if count in (5500,8000):
            timing+=time.monotonic()-t0
            output=dest if count==8000 else U/'at5500'/s
            m.export(output/'sam2.ply')
            print(s,count,round(timing,1),round(logs[-1]['l1'],4),flush=True)
    # Both checkpoints frozen before reading any held-out RGB pixels.
    del tensors,settings,opt,rates
    for k,output in [(5500,U/'at5500'/s),(8000,dest)]:
        meta=read(output/'sam2.json')
        assert meta['xyz_sha']==init['ids']and meta['feature_sha']==init['frozen']
        m=Scene(output/'sam2.ply');records=[]
        with torch.inference_mode():
            for j,r in enumerate(init['held']):
                i=r['view'];rgb=np.asarray(Image.open(X/s/f'{i}.png').convert('RGB'));assert sha(rgb)==cams[i]['rgb_sha']
                gt=image(rgb);st=setting(cams[i],3);im,alpha=m.render(st)
                measurement=metrics(im,gt,alpha)
                records.append(dict(view=i,base=r['base'],step3536=r['refined'],refined=measurement))
                panel=np.asarray(Image.open(root/f'{i}.png'))
                Image.fromarray(np.concatenate([panel[:,:rgb.shape[1]*2],pic(im)],axis=1)).save(output/f'{i}.png')
        detail=[r for r in logs if r['step']<=k]
        stats=dict(scene=s,source=init['cloud'],cloud=meta['ply_sha'],frozen=meta['feature_sha'],ids=meta['xyz_sha'],n=m.n,
            steps=[2000,512,1024,1964]+([2500]if k==8000 else []),logs=detail,train=vs,exclude=cfg['unused'],held=records,
            native=calib,order=sha(np.asarray(schedule[:k-3536],'i4')),timer_s=time.monotonic()-start,train_s=detail[-1]['elapsed_s'],
            peak_mib=torch.cuda.max_memory_allocated()/2**20)
        write(output/'metrics.json',stats)
        print('eval',s,k,*[round(float(np.mean([r[x]['psnr']for r in records])),3)for x in ['base','step3536','refined']],flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.28)
    cv2.setNumThreads(1);torch.set_num_threads(1)
    for s,c in read(U/'metrics/train.json').items():
        fit(s[2:],c);torch.cuda.empty_cache()
