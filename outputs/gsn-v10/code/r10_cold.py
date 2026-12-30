"""Independent camera split. Only the 5500-step V6 train-only cold seed enters.
This has a different topology and is not interchangeable with the GUI point IDs.
"""
from pathlib import Path
import sys,tempfile,gc,json,time,argparse
import numpy as np
import torch
import coldpack6 as cold
from input5_geometry import workspace
from r10_train import ROOT,TMP,SCENES,Teacher6,device,get_params,loadp,matrix,gt,order_of,base
from r10_eval import scores,save
from r10_pack import encode,decode
from math import cos,pi
FOLDER=ROOT/'render/cold'
CACHE=TMP/'cold'
def restore_seed(sc):
    records=json.loads((cold.STORE/'manifest.json').read_text())
    info,raw,seed=cold.decode(cold.read_data(sc,'input',records),sc,'input')
    offset=raw.index(b'end_header\n')+11
    h=raw[:offset]
    x=np.frombuffer(raw,dtype='<f4',offset=offset).reshape(-1,110).copy()
    assert base.file_digest(h,x)==info['ply_sha256']
    return h,x
def restore_final(sc,where=CACHE):
    h,x=restore_seed(sc)
    info=json.loads((where/f'{sc}.json').read_text())
    z=(where/f'{sc}.zst').read_bytes()
    assert base.sha(z)==info['zstd']
    x[:,:61]=decode(x[:,:61],z)
    assert base.file_digest(h,x)==info['ply_sha']and base.sha(x[:,61:93])==info['feature_sha']
    return h,x
def setup(sc,S,td):
    t=Teacher6(sc)
    conf=json.loads((cold.EVAL/f'{sc}.json').read_text())
    train,held=[list(map(int,conf[k]))for k in ('train','held')]
    assert len(set(train+held))==len(train)+len(held)==conf['registered']
    assert set(train).isdisjoint(held)
    project=Path(t.cfg['project'])
    sys.path[:0]=[str(project),str(project/'libs')]
    p=td/'base.ply'
    h,x=restore_seed(sc)
    with p.open('wb')as f:f.write(h);x.tofile(f)
    (td/'config.json').write_text(json.dumps(dict(t.cfg,model=str(p),workspace=str(workspace(sc)))))
    R=S.Renderer(td)
    assert len(R.m._xyz)==len(x) and R.m.active_sh_degree==3 and set(train+held)<=set(R.v)
    assert not R.m._semantic.requires_grad
    assert base.sha(R.m._semantic.cpu().numpy())==base.sha(x[:,61:93])
    p.unlink()
    return h,x,R,train,held
@torch.no_grad()
def evaluate(sc,R,x,held,step,snap):
    old={int(q['view']):q for q in base.read_csv(cold.EVAL/f'{sc}_input.csv')if q['step']=='5500'}
    assert set(old)==set(held)
    rows=[]
    for v in held:
        img=gt(R,v)
        c=R.camera(v)
        c._semantic_cuda_cache=torch.zeros((32,*img.shape[1:]),device='cuda')
        try:out=R.render(c,R.m,R.pipe,R.bg)
        finally:c._semantic_cuda_cache=None
        q=scores(out,img)
        diff=abs(float(old[v]['psnr'])-q['psnr'])if step==5500 else -1.
        if v==held[0] and str(step)in ('5500','5740','8140','protected'):
            save(out['render'],FOLDER/sc/f'{step}_{v}.png')
            if step==5500:save(img,FOLDER/sc/f'photo_{v}.png')
        rows.append(dict(scene=sc,step=step,view=v,points=len(x),feature_sha=base.sha(x[:,61:93]),ply_sha=snap,prior_psnr_error=diff,**q))
    print(sc,step,'dB %.6f'%np.mean([x['psnr']for x in rows]),'max_error',max(y['prior_psnr_error']for y in rows),flush=True)
    return rows
def run(sc,S,td):
    if (FOLDER/sc/'views.csv').exists():return
    h,x,R,train,held=setup(sc,S,td)
    from utils.training import create_window,_ssim
    m=R.m;params=get_params(m)
    images={v:gt(R,v)for v in train};cams={v:R.camera(v)for v in train}
    centers=torch.stack([c.camera_center for c in cams.values()])
    radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    zero={size:torch.zeros((32,*size),device='cuda')for size in set(tuple(img.shape[1:])for img in images.values())}
    window=create_window(11,3).cuda()
    phases=[(240,[1.6e-6*radius,5.e-4,1.e-4,.00025],8.),
            (1200,[3.2e-6*radius,8.e-4,2.e-4,.00125,.005,.0000625],4.),
            (1200,[1.6e-6*radius,5.e-4,1.e-4,.000625,.0025],4.)]
    t0=time.monotonic();offset=0
    snapshots={5500:x};timing=[]
    torch.cuda.reset_peak_memory_stats()
    print('start',sc,len(x),len(train),len(held),flush=True)
    for steps,rates,sigma in phases:
        order=order_of(train,steps,offset)
        assert set(order)==set(train)and not set(order)&set(held)
        for j,p in enumerate(params):p.grad=None;p.requires_grad_(j<len(rates))
        opt=torch.optim.Adam([dict(params=[q],lr=lr)for q,lr in zip(params,rates)],eps=1.e-10,fused=True)
        for n,v in enumerate(order):
            for group,rate in zip(opt.param_groups,rates):group['lr']=rate*(.1+.9*cos(.5*pi*n/steps)**2)
            opt.zero_grad(set_to_none=True)
            y=images[v];c=cams[v]
            c._semantic_cuda_cache=zero[tuple(y.shape[1:])]
            try:pkg=R.render(c,m,R.pipe,R.bg)
            finally:c._semantic_cuda_cache=None
            pred=pkg['render']
            loss=.8*((pred-y).square()+(sigma/255.)**2).sqrt().mean()+.2*(1-_ssim(pred,y,window,11,3))
            loss.backward();opt.step()
            if n==0 or (n+1)%400==0:
                print(sc,offset+5500+n+1,round(time.monotonic()-t0,2),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            del loss,pred,pkg
        del opt
        offset+=steps
        stage=offset+5500
        snapshots[stage]=matrix(x,m)
        assert np.array_equal(snapshots[stage][:,61:],x[:,61:]) and np.isfinite(snapshots[stage]).all()
        timing.append(dict(scene=sc,step=stage,elapsed=time.monotonic()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20,
           train=len(train),held=len(held),order_sha=base.sha(np.array(order,dtype='<i4'))))
    del images,cams,zero
    # Fixed protocol. All snapshots exist before any assessment pixel is read.
    y=snapshots[8140]
    blob=encode(x[:,:61],y[:,:61])
    CACHE.mkdir(exist_ok=True,parents=True)
    base.write_file(CACHE/f'{sc}.zst',blob)
    meta=dict(scene=sc,n=len(x),train=train,held=held,feature_sha=base.sha(x[:,61:93]),start=base.file_digest(h,x),ply_sha=base.file_digest(h,y),zstd=base.sha(blob),bytes=len(blob))
    base.write_file(CACHE/f'{sc}.json',json.dumps(meta,indent=2).encode())
    assert np.array_equal(decode(x[:,:61],blob),y[:,:61])
    rows=[]
    for stage,y in snapshots.items():
        with torch.no_grad():loadp(y,params)
        rows+=evaluate(sc,R,x,held,stage,base.file_digest(h,y))
    base.write_csv(FOLDER/sc/'train.csv',timing)
    base.write_csv(FOLDER/sc/'views.csv',rows)
if __name__=='__main__':
    S,driver=device()
    cases=sys.argv[1:]or list(SCENES)
    for sc in cases:
        with tempfile.TemporaryDirectory(dir=TMP)as td:run(sc,S,Path(td))
        gc.collect();torch.cuda.empty_cache()
