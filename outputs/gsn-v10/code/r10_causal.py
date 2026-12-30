"""Controlled single-step teacher intervention, never writes checkpoint data.
Use one warm checkpoint and one precomputed RGB Adam update for all five
counterfactuals. First train-view probe with a blank target is a negative control.
"""
import gc,tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from r10_train import device,boot,get_params,gt,direction,step,representation,plan,TMP
from r10_pack import ROOT,STORE,V9,base,SCENES,ARMS,restore,field
from render9_backend import overlay

def cat(ps):return torch.cat([p.detach()for p in ps],dim=1).cpu().numpy()
def run(sc,S,td):
    h,x=restore(sc,'warm')
    t,R,train,held=boot(sc,S,td,h,x)
    from utils.training import _ssim,create_window
    R.render=overlay()
    m=R.m;params=get_params(m)
    for j,p in enumerate(params):p.requires_grad_(j<5)
    centers=torch.stack([R.camera(i).camera_center for i in t.views])
    radius=float((centers-centers.mean(0)).norm(dim=1).max())*1.1
    rates=[1.6e-6*radius,5.e-4,1.e-4,.000625,.0025]
    opt=torch.optim.Adam([dict(params=[q],lr=rate)for q,rate in zip(params,rates)],eps=1.e-10,fused=True)
    v=plan[sc]['train'][0]
    assert v in train and v not in held
    target=gt(R,v);c=R.camera(v)
    empty=torch.zeros((32,*target.shape[1:]),device='cuda')
    def pred(g):
        c._semantic_cuda_cache=g
        try:return R.render(c,m,R.pipe,R.bg)
        finally:c._semantic_cuda_cache=None
    out=pred(empty);y=out['render']
    loss=.8*((y-target).square()+(4./255)**2).sqrt().mean()+.2*(1-_ssim(y,target,create_window(11,3).cuda(),11,3))
    loss.backward()
    before=[p.detach().clone()for p in params]
    opt.step()
    rgb=[p.detach().clone()for p in params]
    raw=cat(rgb[:3])
    def set_params(src):
        with torch.no_grad():
            for p,q in zip(params,src):p.copy_(q)
    def state_sha():
        return base.sha(cat([q for p in params[:3]for q in (p.grad,opt.state[p]['exp_avg'],opt.state[p]['exp_avg_sq'])]))
    signature=state_sha()
    rows=[]
    anchor=base.restore(sc,'rgb')[1][:,(*range(3),*range(55,61))]
    w=np.load(STORE/sc/'reliability.npy')[:,None]
    safe=lambda p:anchor+w*(p-anchor)
    raw_safe=safe(raw)
    for name in ['blank',*ARMS[1:]]:
        teacher='sam1'if name=='blank'else name
        set_params(before)
        f=field(sc,teacher,len(x))
        m._semantic=torch.from_numpy(f).cuda()
        if name=='blank':g=empty
        else:
            with np.load(V9/f'models/general9/local/{sc}_{name}.npz')as basis:
                grid=representation(name,sc,v,basis)[0]
                g=F.interpolate(grid[None].cuda(),size=target.shape[1:],mode='bilinear',align_corners=False)[0].contiguous()
        z=pred(g)
        assert torch.equal(z['render'],y)
        aux=direction(z['frozen_render'],g)
        gs=torch.autograd.grad(aux,params[:3])
        set_params(rgb)
        assert base.sha(cat(params[:3]))==base.sha(raw)and signature==state_sha()
        with torch.no_grad():
            stat=torch.stack([step(opt,p,s,0,j,True)for j,(p,s)in enumerate(zip(params,gs))]).sum(0).cpu().numpy()
        assert signature==state_sha()
        alt=cat(params[:3]);alt_safe=safe(alt)
        changed=int((alt!=raw).any(1).sum());kept=int((alt_safe!=raw_safe).any(1).sum())
        assert np.isfinite(alt).all()and int(stat[2])==0
        if name=='blank':assert changed==kept==0 and aux.item()==0 and np.count_nonzero(cat(gs))==0
        else:assert changed>0 and kept>0
        rows.append(dict(scene=sc,view=v,teacher=name,n=len(raw),frozen=base.sha(f),target=base.sha(g.cpu().numpy()),
            rgb_adam=signature,rgb_step=base.sha(raw),sem_grad=base.sha(cat(gs)),step=base.sha(alt),protected=base.sha(alt_safe),
            loss=aux.item(),active=int(stat[0]),accepted=int(stat[1]),adverse=int(stat[2]),changed=changed,protected_changed=kept,
            xyz_changed=int((alt[:,:3]!=raw[:,:3]).any(1).sum()),delta_l2=float(np.linalg.norm((raw-alt).astype('f8')))))
        del z,gs,aux
    assert len({q['protected']for q in rows})==len(rows)
    print(sc,'controlled single-step differences',*[q['protected_changed']for q in rows],flush=True)
    return rows
if __name__=='__main__':
    S,driver=device();rows=[]
    for sc in SCENES:
        with tempfile.TemporaryDirectory(dir=TMP)as td:rows.extend(run(sc,S,Path(td)))
        base.write_csv(ROOT/'metrics/r10_causal.csv',rows)
        gc.collect();torch.cuda.empty_cache()
