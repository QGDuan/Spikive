"""Isolate whether the project's screen-radius criterion sees its input.
Use a no-gradient clone/split pass and disable the independent world/alpha rules.
No production code is patched. Measurement is on the same physical field.
"""
from fit20 import *
from native30 import measurements
import yaml

@torch.no_grad()
def main():
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(2200*MIB/torch.cuda.get_device_properties(0).total_memory)
    s,t=SCENES[0],FIELDS[0]
    m,ref=base(s,t)
    d=load_views(s,False)
    photos=cameras(s)[4]
    size=zeros(m.num_points)
    for v in photos:
        out=live_render(d.cam[v],m,d.pipe,d.bg)
        size=torch.maximum(size,out['radii'].float())
        del out
    del d
    threshold=20
    high=size>threshold
    assert 0<int(high.sum())<m.num_points
    r=dict(scene=s,teacher=t,n=m.num_points,view_ids=photos,above=int(high.sum()),threshold=threshold,
           screen=sha(size.cpu().numpy()),max_before=float(size.max()),feature_before=sha(m._semantic.cpu().numpy()))
    opt=yaml.safe_load((NATIVE/'config/default.yaml').read_text())['gs']['optimization']
    assert not (m.get_scaling.max(dim=1).values>1.e8).any()
    m.setup_optimizer(opt,1.e9)
    m.max_radii2D=size
    m.xyz_gradient_accum.zero_();m.denom.fill_(1.)
    m.densify_and_prune(max_grad=1.,min_opacity=0.,extent=1.e9,max_screen_size=threshold)
    r.update(max_after=float(m.max_radii2D.max()),n_after=m.num_points,
        feature_after=sha(m._semantic.cpu().numpy()),source=sha((NATIVE/'core/model.py').read_bytes()))
    assert r['n_after']==r['n'] and r['max_after']==0 and r['feature_after']==r['feature_before']
    held=load_views(s,True)
    stamp=measurements(m,held)
    m._opacity[high]=-100.
    pressure=measurements(m,held)
    for name,result in [('original',stamp),('direct_suppression',pressure)]:
        r[name]={k:float(np.mean([v[k]for v in result.values()]))for k in ['psnr','ssim','alpha','coverage']}
        r[name+'_views']=result
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
