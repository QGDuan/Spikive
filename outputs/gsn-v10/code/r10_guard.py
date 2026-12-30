"""Cross-fit the reliability of a radiance/geometry proposal from TRAIN photos.
The two probe optimizers never see the views used to score their update.
The 43 evaluation photos are never opened. V8's geometry/appearance are the anchor.
"""
import sys,math,time,json,tempfile,gc
from pathlib import Path
import numpy as np
import torch
from r10_pack import ROOT,STORE,SCENES,base
from r10_train import device,TMP,boot,gt,get_params,loadp,order_of
def solve(sc,S,td):
    dst=STORE/sc
    if (dst/'reliability.json').exists():return
    h,x=base.restore(sc,'rgb')
    t,R,train,held=boot(sc,S,td,h,x)
    return calibrate(sc,R,h,x,train,held,dst,ROOT/'render'/sc)
def calibrate(sc,R,h,x,train,held,dst,folder):
    from utils.training import create_window,_ssim
    m=R.m;params=get_params(m)
    ui={v:gt(R,v)for v in train}
    cam={v:R.camera(v)for v in train}
    zeros={k:torch.zeros((32,*k),device='cuda')for k in {tuple(y.shape[1:])for y in ui.values()}}
    def shot(v,colors=None):
        c=cam[v]
        c._semantic_cuda_cache=zeros[tuple(ui[v].shape[1:])]
        try:return R.render(c,m,R.pipe,R.bg,override_color=colors)['render']
        finally:c._semantic_cuda_cache=None
    # No image selection by test metrics. The number of passes defines probe cost.
    steps=360
    traces=[]
    t0=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    window=create_window(11,3).cuda()
    folds=[train[::2],train[1::2]]
    assert set(folds[0]).isdisjoint(folds[1])and set(folds[0]+folds[1])==set(train)
    stats=torch.zeros((len(x),3),device='cuda')
    scores=[]
    for j,fit in enumerate(folds):
        val=folds[1-j]
        assert not set(val)&set(fit) and not set(fit+val)&set(held)
        centers=torch.stack([cam[v].camera_center for v in fit])
        radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
        rates=[3.2e-6*radius,8.e-4,2.e-4,.00125,.005,.0000625]
        order=order_of(fit,steps,240)
        with torch.no_grad():
            loadp(x,params)
            before={v:shot(v).clamp(0,1)for v in val}
        for p in params:p.requires_grad_(True);p.grad=None
        opt=torch.optim.Adam([dict(params=[q],lr=lr)for q,lr in zip(params,rates)],eps=1.e-10,fused=True)
        for n,v in enumerate(order):
            ratio=.1+.9*math.cos(.5*math.pi*n/steps)**2
            for group,rate in zip(opt.param_groups,rates):group['lr']=rate*ratio
            opt.zero_grad(set_to_none=True)
            y=shot(v)
            loss=.8*((y-ui[v]).square()+(4./255)**2).sqrt().mean()+.2*(1-_ssim(y,ui[v],window,11,3))
            loss.backward();opt.step()
            del y,loss
        del opt
        with torch.no_grad():
            after={v:shot(v).clamp(0,1)for v in val}
            loadp(x,params)
        for p in params:p.requires_grad_(False);p.grad=None
        colors=torch.ones((len(x),3),device='cuda',requires_grad=True)
        for v in val:
            d=after[v]-before[v]
            r=ui[v]-before[v]
            coeff=torch.stack(((d*r).sum(0),d.square().sum(0),r.square().sum(0)))
            # Override RGB with independent unit placeholders. The color adjoint
            # pushes each moment through EXACT w_i = T_i * alpha_i.
            w=torch.autograd.grad((shot(v,colors)*coeff).sum(),colors)[0]
            stats+=w
            scores.append(dict(scene=sc,fold=j,view=v,pre_mse=float(r.square().mean()),post_mse=float((r-d).square().mean()),
                               residual_dot=float(coeff[0].mean()),delta2=float(coeff[1].mean())))
        traces.append(dict(train=fit,validation=val,train_order=base.sha(np.array(order,dtype='<i4')),seconds=time.monotonic()-t0))
        print(sc,j,steps,round(time.monotonic()-t0,2),flush=True)
        del before,after
    assert {q['view']for q in scores}==set(train)
    # Shared empirical regularizer. One average point's worth of information
    # centers weakly observed updates on the aggregate projected least-squares step.
    a,b,c=stats.unbind(1)
    mean_b=b.mean().clamp_min(1.e-20)
    pooled=(a.mean()/mean_b).clamp(0.,1.)
    factor=((a+pooled*mean_b)/(b+mean_b)).clamp(0.,1.).cpu().numpy()
    assert np.isfinite(factor).all()
    folder.mkdir(exist_ok=True,parents=True)
    base.write_csv(folder/'reliability_train.csv',scores)
    with (dst/'reliability.npy').open('wb')as out:np.save(out,factor,allow_pickle=False)
    record=dict(scene=sc,base=base.file_digest(h,x),steps=steps,folds=traces,sha=base.sha(factor),n=len(x),
                mean=float(factor.mean()),zero=float((factor==0).mean()),full=float((factor==1).mean()),pooled=float(pooled),
                rms_change=float((b.mean()/c.mean()).sqrt()),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    base.write_file(dst/'reliability.json',json.dumps(record,indent=2).encode())
    print(sc,'factor',record['mean'],'aggregate',record['pooled'],'memory',record['peak_mib'],flush=True)
if __name__=='__main__':
    S,driver=device()
    for sc in sys.argv[1:]or list(SCENES):
        with tempfile.TemporaryDirectory(dir=TMP)as td:solve(sc,S,Path(td))
        gc.collect();torch.cuda.empty_cache()
