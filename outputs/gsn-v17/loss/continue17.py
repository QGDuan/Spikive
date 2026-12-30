"""Controlled short opacity continuations, using the actual two FHGS loss channels.
No test photos are loaded until the model files are committed to a manifest.
"""
import kernel, sys, time, json
from laws import physical, load_views, session, measurements, sha, render, cameras, read, dump, torch, np, F, _ssim, math, SCENES, FIELDS
from pathlib import Path
D=Path(__file__).resolve().parent
R=kernel.RUN
A=R.parent/'fhgs/grids32'
# (identifier, activation, weight of each of the two semantic losses, remove radial derivative)
arms=[('rgb',0,0.,False),('native',0,.025,False),('half',0,.0125,False),
      ('soft',1,.025,False),('old_pair',2,.025,False),('low',4,.025,False),
      ('cosine',3,.025,False),('rational',5,.025,False),('conditional',0,.025,True)]
def semantic(out,relative=False):
    gt=out['rend_fgt_dist']; cf=out['rend_fcf_dist']
    if relative:
        a=out['rend_alpha'].clamp_min(1e-6)
        z=a.detach()/a
        return (gt*z+cf*z.square()).mean()
    return (gt+cf).mean()
def photometric(out,d,v):
    pred=out['render']
    return .8*(pred-d.gt[v]).abs().mean()+.2*(1-_ssim(pred,d.gt[v],d.window,11,3))
def grids(sc,t,views):
    path=D.parent/('fhgs' if t.startswith('sam') else 'train')/'metrics'/f'{t}_train.csv'
    src={int(r['view']):r['grid'] for r in read(path) if r['scene']==sc}
    assert set(views)==set(src)
    f={}
    for v in views:
        a=np.load(A/t/sc/f'{v}.npy')
        assert sha(a)==src[v]
        f[v]=torch.tensor(a,device='cuda',dtype=torch.float32)
    return f
def measure(sc,t,d,switch,kern):
    start=time.monotonic();m,info=physical(sc,t)
    views=cameras(sc)[4]
    assert len(views)==15 and set(views)<=set(d.train) and not d.held
    data=grids(sc,t,views)
    base=m._opacity.detach().clone()
    fid=sha(m._semantic.detach().cpu().numpy())
    rows=[]; results=[]; data_out={}
    first=views[0]
    assert m._semantic.requires_grad==False
    for label,k,coef,relative in arms:
        switch(k)
        m._opacity=torch.nn.Parameter(base.clone())
        opt=torch.optim.Adam([m._opacity],lr=.025,eps=1.e-10,fused=True)
        for i,v in enumerate(views):
            opt.param_groups[0]['lr']=.025*(.1+.9*math.cos(.5*math.pi*i/len(views))**2)
            opt.zero_grad(set_to_none=True)
            camera=d.cam[v]
            h,w=d.gt[v].shape[1:]
            teacher=F.interpolate(data[v][None],size=(h,w),mode='bilinear',align_corners=False)[0].contiguous()
            camera._semantic_cuda_cache=teacher
            o=kern(camera,m,d.pipe,d.bg)
            assert o['semantic'].data_ptr()==teacher.data_ptr()
            gr=photometric(o,d,v)
            gs=semantic(o,relative)
            if i==0:
                if label=='rgb':
                    reference=render(camera,m,d.pipe,d.bg)
                    for key in ('rend_fgt_dist','rend_fcf_dist','rend_alpha','render'):
                        print(key,reference[key].mean().item(),o[key].mean().item(),(reference[key]-o[key]).abs().max().item(),flush=True)
                    grad0=torch.autograd.grad(semantic(reference),m._opacity)[0]
                    delta=(grad0-torch.autograd.grad(gs,m._opacity,retain_graph=True)[0]).norm()/grad0.norm().clamp_min(1e-12)
                    assert delta<3.e-4,(sc,t,delta.item())
                    loss0=float(gs.detach())
                    assert loss0>0
                    del reference,grad0
                if k==0:
                    assert abs(float(gs.detach())-loss0)<1e-6
            # Explicit gradients on the same current iterate. Each arm updates opacity only.
            rg=torch.autograd.grad(gr,m._opacity,retain_graph=True)[0]
            sg=torch.autograd.grad(gs,m._opacity)[0]
            m._opacity.grad=rg+coef*sg
            opt.step()
            with torch.no_grad():
                a=rg.flatten(); b=sg.flatten()
                n=a.norm(); q=b.norm()
                terms=torch.stack([gr,gs,o['rend_fgt_dist'].mean(),o['rend_fcf_dist'].mean(),n,q,
                     (a*b).sum()/(n*q).clamp_min(1e-20),
                     b.sum()/b.abs().sum().clamp_min(1e-20), (b.abs()*(a*b<0)).sum()/b.abs().sum().clamp_min(1e-20)])
                results.append((label,v,i,terms))
            camera._semantic_cuda_cache=camera._semantic_cpu
            del o,teacher,gr,gs,rg,sg
        final=m._opacity.detach().cpu().numpy()
        assert np.isfinite(final).all() and m._semantic.grad is None
        data_out[label]=final
    assert sha(m._semantic.detach().cpu().numpy())==fid
    for label,v,i,values in results:
        assert torch.isfinite(values).all()
        rows.append(dict(scene=sc,teacher=t,arm=label,view=v,step=i+1,**dict(zip('rgb sem gt cf grad_rgb grad_sem cos signed conflict'.split(),values.cpu().tolist()))))
    out=D/'metrics'/f'{sc}_{t}'
    dump(out.with_suffix('.csv'),rows)
    dst=R/f'{sc}_{t}.npz'
    np.savez(dst,**data_out)
    rec=dict(scene=sc,teacher=t,frozen=fid,initial=sha(base.cpu().numpy()),outputs={k:sha(x)for k,x in data_out.items()},
             reference_relative_gradient_error=delta.item(),reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    out.with_suffix('.json').write_text(json.dumps(rec,indent=1))
    print(sc,t,'s',round(time.monotonic()-start,2),'grad error',rec['reference_relative_gradient_error'],'MiB',rec['reserved_mib'],flush=True)
def main():
    assert not (D/'lock.json').exists()
    driver=session();switch,kern=kernel.load()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(4250*2**20/torch.cuda.get_device_properties(0).total_memory)
    for t in FIELDS:
        while not all((A/t/s/'READY').exists()for s in SCENES):
            time.sleep(3)
        for sc in SCENES:
            if (D/'metrics'/f'{sc}_{t}.json').exists() and (R/f'{sc}_{t}.npz').exists():continue
            d=load_views(sc,False)
            measure(sc,t,d,switch,kern)
            del d
            torch.cuda.empty_cache()
    files=[*D.glob('*.py'), *D.glob('*.sh'), *D.glob('metrics/*.csv'),*D.glob('metrics/*.json')]
    assert len(list(D.glob('metrics/*.json')))==32
    lock=dict(arms=arms,files={str(p.relative_to(D)):kernel.digest(p) for p in sorted(files)},build=json.loads((R/'build.json').read_text()))
    (D/'lock.json').write_text(json.dumps(lock,indent=1))
if __name__=='__main__':main()
