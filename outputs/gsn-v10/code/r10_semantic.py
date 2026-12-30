"""Teacher direction check, never used by RGB fitting or the confidence estimator."""
import sys,tempfile,time,gc
from statistics import mean
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from r10_train import device,boot,get_params,loadp,representation,plan,TMP
from r10_pack import ROOT,V9,base,SCENES,ARMS,restore,field
from render9_backend import overlay
@torch.no_grad()
def run(sc,S,td):
    final=ROOT/f'render/{sc}/transport.csv'
    if final.is_file():return
    h,x=base.restore(sc,'rgb')
    t,R,train,held=boot(sc,S,td,h,x)
    del x
    fn=overlay();rows=[]
    proof={(r['teacher'],r['arm'],int(r['view'])):r for r in base.read_csv(V9/'metrics/render9_semantic_views.csv')if r['scene']==sc}
    for key in ['safe_rgb',*(f'safe_{k}'for k in ARMS[1:])]:
        h,x=restore(sc,key)
        refs={int(r['view']):r for r in base.read_csv(ROOT/f'render/{sc}/{key}_views.csv')}
        loadp(x,get_params(R.m))
        teachers=ARMS[1:]if key=='safe_rgb'else [key[5:]]
        for name in teachers:
            f=field(sc,name,len(x))
            sha=base.sha(f)
            if key!='safe_rgb':assert base.sha(x[:,61:93])==sha
            R.m._semantic=torch.from_numpy(f).cuda()
            with np.load(V9/f'models/general9/local/{sc}_{name}.npz')as basis:
                for v in plan[sc]['test']:
                    assert v in held and v not in train
                    old=proof[name,'trust_rgb'if key=='safe_rgb'else'trust',v]
                    assert old['sha']==sha
                    c=R.camera(v)
                    grid=representation(name,sc,v,basis,assessment=True)[0]
                    target=F.interpolate(grid[None].cuda(),size=(c.image_height,c.image_width),mode='bilinear',align_corners=False)[0].contiguous()
                    c._semantic_cuda_cache=target
                    try:out=fn(c,R.m,R.pipe,R.bg)
                    finally:c._semantic_cuda_cache=None
                    assert base.sha(out['rend_alpha'].cpu().numpy())==refs[v]['alpha_sha']
                    z=out['frozen_render']
                    valid=(z.norm(dim=0)>1.e-6)&(target.norm(dim=0)>1.e-6)
                    cos=(F.normalize(z,dim=0)*F.normalize(target,dim=0)).sum(0)*valid
                    current=float(cos.mean());previous=float(old['cosine_zero'])
                    rows.append(dict(scene=sc,teacher=name,method='rgb'if key=='safe_rgb'else'teacher',view=v,sha=sha,v9=previous,v10=current,
                        delta=current-previous,known=float(cos.sum()/valid.sum()),valid=float(valid.float().mean())))
                    del out,z,target,valid,cos
        del x
    base.write_csv(final,rows)
    print(sc,len(rows),flush=True)
def aggregate():
    rows=sum([base.read_csv(ROOT/f'render/{sc}/transport.csv')for sc in SCENES],[])
    assert len(rows)==2*4*18
    stats=[]
    for method in ('rgb','teacher'):
        for teacher in (*ARMS[1:],'four'):
            q=[r for r in rows if r['method']==method and (teacher=='four'or r['teacher']==teacher)]
            stats.append(dict(method=method,teacher=teacher,n=len(q),**{k:mean(mean(float(r[k])for r in q if r['scene']==s)for s in SCENES)for k in ('v9','v10','delta','known','valid')}))
    base.write_csv(ROOT/'metrics/r10_transport_views.csv',rows)
    base.write_csv(ROOT/'metrics/r10_transport.csv',stats)
    print(stats[-1],flush=True)
if __name__=='__main__':
    S,driver=device()
    for sc in SCENES:
        for _ in range(3600):
            if (ROOT/f'render/{sc}/safe_radio_views.csv').exists():break
            time.sleep(1.)
        with tempfile.TemporaryDirectory(dir=TMP)as td:run(sc,S,Path(td))
        gc.collect();torch.cuda.empty_cache()
    aggregate()
