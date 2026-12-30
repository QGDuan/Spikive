"""Real 32-field adapter integration. Separate from quality experiments.

Exercise a single native topology event on short RGB-only gradients. No claim
that the 15 burn-in samples equal the 600-step native schedule.
"""
import gc,json,time,tempfile,yaml
from pathlib import Path
from fit20 import (load_views,live_render,setup,sha,job,SCENES,FIELDS,cameras,PARAMS,
                   NATIVE,R,base,torch,np,dump,zeros)
from utils.training import _ssim
from train15 import matrix,ply
from export21 import J,U16
from frames21 import model
from checkpoint21 import TrackedField

def check(m,a):
    a.validate()
    assert len(a.serial)==m.num_points and a.serial.unique().numel()==m.num_points
    assert torch.equal(m.livo_source_flags,a.uid*7+3)
    assert torch.equal(m._semantic,a.features[a.uid])
    for g in m.optimizer.param_groups:
        p=g['params'][0]
        assert p.shape[0]==len(a.uid)
        state=m.optimizer.state.get(p)
        if state:
            assert state['exp_avg'].shape==state['exp_avg_sq'].shape==p.shape

def fit(s,t,d,opt):
    start=time.monotonic()
    torch.manual_seed(2640)
    torch.cuda.reset_peak_memory_stats()
    src,_=base(s,t)
    views=cameras(s)[4]
    assert len(views)==15 and set(views)<=set(d.train) and not d.held
    xyz=torch.stack([d.cam[v].camera_center for v in views])
    extent=float((xyz-xyz.mean(0)).norm(dim=1).max())*1.1
    n=src.num_points
    assert src.livo_source_flags is None
    # A distinct sentinel checks that the ID tracker never repurposes sensor metadata.
    src.livo_source_flags=torch.arange(n,device='cuda')*7+3
    ss=sha(src._semantic.cpu().numpy())
    a=TrackedField(src,s,t)
    for k in PARAMS:
        getattr(src,k).requires_grad_(True)
    src.max_radii2D=zeros(n)
    src.setup_optimizer(opt,extent)
    for i,v in enumerate(views,1):
        src.update_learning_rate(i)
        out=live_render(d.cam[v],src,d.pipe,d.bg)
        rgb,gt=out['render'],d.gt[v]
        loss=.8*(rgb-gt).abs().mean()+.2*(1-_ssim(rgb,gt,d.window,11,3))
        loss.backward()
        with torch.no_grad():
            src.add_densification_stats(out['viewspace_points'],out['visibility_filter'])
            src.optimizer.step()
            src.optimizer.zero_grad(set_to_none=True)
        del out,rgb,gt,loss
    with torch.no_grad():
        g=(src.xyz_gradient_accum/src.denom).nan_to_num().flatten()
        eligible=g>=opt['densify_grad_threshold']
        large=src.get_scaling.amax(dim=1)>extent*src.percent_dense
        split,clone=int((eligible&large).sum()),int((eligible&~large).sum())
        src.densify_and_prune(opt['densify_grad_threshold'],opt['opacity_cull'],extent,None)
    check(src,a)
    assert a.appended==clone+2*split and a.n==n
    assert a.calls==2 and a.n+a.appended-a.proposed+a.saved==src.num_points
    assert sha(a.features.cpu().numpy())==ss
    rows=src.num_points
    _,x=ply(U16/s/(t+'.ply'))
    order=a.uid.cpu().numpy()
    y=matrix(x[order],src)
    assert np.array_equal(y[:,61:93].view('u4'),x[order,61:93].view('u4'))
    restored=model(y)
    for k in PARAMS:
        getattr(restored,k).requires_grad_(True)
    restored.livo_source_flags=src.livo_source_flags.clone()
    restored.max_radii2D=zeros(rows)
    restored.setup_optimizer(opt,extent)
    restored.optimizer.load_state_dict(src.optimizer.state_dict())
    with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
        side=Path(td)/'ids.npz'
        key=a.save(side)
        b=TrackedField.resume(restored,s,t,side,key)
        size=side.stat().st_size
    check(restored,b)
    assert all(torch.equal(getattr(a,k),getattr(b,k))for k in ('uid','serial','parent','features'))
    # A second native prune after resume must preserve the same parent feature and every UID.
    restored.prune_points((restored.get_opacity[:,0]<opt['opacity_cull']).detach())
    check(restored,b)
    assert torch.equal(a.uid,b.uid) and torch.equal(a.serial,b.serial)
    rec=dict(scene=s,teacher=t,inputs=n,cloned=clone,split=split,native_culls=a.proposed-split-a.saved,
             prevented=a.saved,live_rows=rows,uid_count=b.n,initial_feature=ss,
             inherited_feature=sha(restored._semantic.cpu().numpy()),physical=sha(b.serial.cpu().numpy()),
             parents=sha(b.parent.cpu().numpy()),logical=sha(b.uid.cpu().numpy()),
             compressed_bytes=size,seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    print(job(s,t),clone,split,rec['native_culls'],a.saved,rows,round(rec['seconds'],2),round(rec['peak_mib']),flush=True)
    return rec

if __name__=='__main__':
    driver=setup()
    opt=yaml.safe_load((NATIVE/'config/default.yaml').read_text())['gs']['optimization']
    directory=R/'integration'
    directory.mkdir(exist_ok=True)
    stamp=sha(Path(__file__).read_bytes())
    records=[]
    for s in SCENES:
        d=load_views(s,False)
        for t in FIELDS:
            f=directory/(job(s,t)+'.json')
            if f.exists():
                j=json.loads(f.read_text())
                assert j['script']==stamp
            else:
                j=dict(**fit(s,t,d,opt),script=stamp)
                f.write_text(json.dumps(j))
            records.append(j)
            gc.collect()
        del d
        gc.collect()
        torch.cuda.empty_cache()
    dump(J/'integration.csv',records)
