"""Isolate the instantaneous change in the rendered signal caused by splitting alone.
Use the independently optimized fixed-count twin and the actual list of split parents.
This is a frozen counterfactual, not a saved intermediate training state.
"""
from train15 import *
from utils.training import _ssim
dst=Z/'impulse';dst.mkdir(exist_ok=True)
@torch.no_grad()
def one(sc,t,d,dst=dst,policy=None):
    tag=job(sc,t)
    src=R/f'fixed/{sc}/{t}.ply'
    m=from_ply(src,3);n=len(m._xyz)
    parent=np.load(Z/f'ply/{sc}/{t}.parent.npy')
    log=json.loads((Z/f'metrics/{tag}_train.json').read_text())
    sel=parent[n:];split=n//12
    assert len(sel)==2*split and len(np.unique(sel))==len(sel)
    for i,r in enumerate(log['splits']):assert sha(sel[i*split:(i+1)*split].astype('i8'))==r['parent_sha']
    ids=torch.as_tensor(sel,dtype=torch.long,device='cuda')
    aa=m.get_opacity[ids,0];k=.8
    c=.5*k*math.exp(-(.6/k)**2)
    b=2*aa/(2*k+torch.sqrt((2*k)**2-4*c*aa))
    extra={}
    if policy is not None:b,extra=policy(aa,b)
    center=1-(1-b*math.exp(-.5*(.6/k)**2))**2
    stats=dict(scene=sc,teacher=t,n=n,**extra,parents=len(sel),mean_opacity=float(aa.mean()),parent_gt_half=float((aa>=.5).float().mean()),
         center=float(center.mean()),delta_center=float((center-aa).mean()),darkest_delta=float((center-aa).min()),mean_abs=float((aa-center).abs().mean()),
         mass_integral_error_max=float((2*k*b-c*b*b-aa).abs().max()),cross_alpha_half=float(((aa>=.5)&(center<.5)).float().mean()))
    # The final child's displacement may have moved away from the original split axis.
    # Use the original signed axis flags recorded at run time when available, else identify
    # the closest parent tangent from its two fitted children by scale-normalized offset.
    h,y=ply(Z/f'ply/{sc}/{t}.ply')
    diff=torch.tensor(y[n:,:3]-y[sel,:3],device='cuda')
    axes=build_rotation(m._rotation[ids])[:,:,:2]
    cross=(diff[:,:,None]*axes).sum(1).abs()/m.get_scaling[ids]
    axis=cross.argmax(1)
    stats.update(axis0=int((axis==0).sum()),axis0_logged=sum(r['axis0']for r in log['splits']))
    step=(.6*m.get_scaling[ids,axis])[:,None]*axes[torch.arange(len(sel)),:,axis]
    def frame(v):
        a=render(d.cam[v],m,d.pipe,d.bg)
        return a['render'].clamp(0,1),a['rend_alpha']
    original={v:frame(v)for v in d.held}
    idx=torch.as_tensor(parent,dtype=torch.long,device='cuda')
    for key in PARAMS:setattr(m,key,torch.nn.Parameter(getattr(m,key)[idx].contiguous(),requires_grad=False))
    m._semantic=m._semantic[idx].contiguous()
    m._xyz[ids]-=step;m._xyz[n:]+=step
    m._scaling[ids,axis]+=math.log(k);m._scaling[torch.arange(n,n+len(sel)),axis]+=math.log(k)
    m._opacity[ids,0]=torch.logit(b);m._opacity[n:,0]=torch.logit(b)
    rows=[]
    for v in d.held:
        a,al=original[v];f,fl=frame(v);gt=d.gt[v]
        def ps(y):return float(-10*torch.log10((y-gt).square().mean()))
        rows.append(dict(scene=sc,teacher=t,view=v,before=ps(a),after=ps(f),diff=ps(f)-ps(a),L1=float((a-f).abs().mean()),
             alpha_change=float((fl-al).mean()),alpha_l1=float((fl-al).abs().mean()),flip=float(((fl>=.5)!=(al>=.5)).float().mean()),
             energy=float((f-a).square().mean()),alignment=float((2*(a-gt)*(f-a)).mean())))
    dump(dst/f'{tag}.csv',rows);dump(dst/f'{tag}_optical.csv',[stats])
    print('DONE',tag,round(stats['delta_center'],5),round(np.mean([r['diff']for r in rows]),5))
if __name__=='__main__':
    driver=setup_device();torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(2600*2**20/torch.cuda.get_device_properties(0).total_memory)
    while True:
        wanted=[(s,t)for s in SCENES for t in FIELDS if not (dst/f'{s}_{t}_optical.csv').is_file()]
        if not wanted:break
        for sc in SCENES:
            tasks=[t for s,t in wanted if s==sc and (Z/f'metrics/{s}_{t}_train.json').is_file() and (Z/f'ply/{s}/{t}.json').is_file()]
            if tasks:
                d=prepare(sc)
                for t in tasks:one(sc,t,d);gc.collect();torch.cuda.empty_cache()
                del d
        time.sleep(6)
