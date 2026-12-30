"""Held RGB equivalence, frozen projection consistency and basis-invariant alignment. No training decisions."""
from common35 import *
import csv,time
b=activate()
from verify_field import feature
from paired_light import cka
torch=b.torch;fn=b.F
torch.cuda.set_per_process_memory_fraction(.23)
@torch.inference_mode()
def check(s,enc):
    dst=Q/f'metrics/held/{s}.json'
    if dst.is_file():return
    m0=b.op.Scene(root(s)/'sam2.ply');m1=b.op.Scene(K/'ply'/s/'sam2.ply')
    a=js(root(s)/'sam2.json');z=js(K/'ply'/s/'sam2.json')
    assert a['geometry_sha']==z['geometry_sha']==digest(m0.base[:,:61])==digest(m1.base[:,:61])
    assert np.array_equal(m0.base[:,:61],m1.base[:,:61])
    def basis(folder):
        with np.load(folder/'basis.npz')as d:
            w=b.tensor(d['W']);return w,w@b.tensor(d['mu'])
    cases=[('old',m0,basis(root(s))),('new',m1,basis(K/'ply'/s))]
    rows=[]
    for v,rgb,c in b.frames(s[2:],False):
        assert v not in plan[s]['train'] and v in js(root(s)/'input.json')['held']
        raw,grids=enc.extract(rgb)
        gt=b.op.image(rgb);cfg=b.op.setting(c,3);w,h=c['size']
        def interp(u):return fn.interpolate(u[None],size=(h,w),mode='bilinear',align_corners=False)[0]
        row=dict(scene=s,view=v,rgb=digest(rgb))
        for label,cloud,(mat,off) in cases:
            y,al=b.fast(cloud,cfg)
            if label=='old':
                base=y;alpha=al;row.update(b.op.metrics(y,gt,al))
            else:
                assert torch.equal(y,base) and torch.equal(al,alpha)
            aa,bb=[torch.einsum('dc,chw->dhw',p,x)for p,x in zip([mat[:,:32],mat[:,32:]],grids)]
            truth=fn.normalize(interp(aa)+interp(bb)-off[:,None,None],dim=0)
            pred,mass=feature(cloud,b.tensor(cloud.base[:,61:93]),c)
            row[label+'_cos']=float(((pred*truth).sum(0)*mass).sum()/mass.sum())
            pooled=fn.adaptive_avg_pool2d((pred*mass).unsqueeze(0),(64,64))[0].flatten(1).T
            weights=fn.adaptive_avg_pool2d(mass.reshape(1,1,h,w),(64,64)).reshape(-1,1)
            pooled=fn.normalize(pooled,dim=1)
            row[label+'_cka']=cka(pooled,fn.normalize(raw.view(-1,256),dim=1),weights/weights.sum())
            del truth,pred,mass
        row['rgb_exact']=True;rows.append(row)
    assert len(rows)==4
    save(dst,rows);print(s,round(np.mean([r['old_cos']for r in rows]),4),round(np.mean([r['new_cos']for r in rows]),4),flush=True)
if __name__=='__main__':
    enc=b.Frozen()
    for s in scenes:check(s,enc);torch.cuda.empty_cache()
    rows=[r for s in scenes for r in js(Q/f'metrics/held/{s}.json')]
    with (Q/'metrics/held.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in ('psnr','ssim','old_cos','new_cos','old_cka','new_cka'):print(k,np.mean([r[k]for r in rows]))
