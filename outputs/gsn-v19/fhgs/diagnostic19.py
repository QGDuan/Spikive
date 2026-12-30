from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(os.environ["PROJECT"])/"tests"))
import torch
from test_fhgs_loss import _ray
for name,kw in [('normal',{}),('reverse',dict(scales=(.33,.45),order=(1,0))),('zero_point',dict(order=(3,1,2))),('zero_target',dict(zero_target=True)),('tiles',dict(tiles=8)),('capped',dict(scales=(.995,.25,.35)))]:
    p,y,r=_ray(**kw)
    for key in y:
        g=torch.autograd.grad(y[key].sum(),p,retain_graph=True)[0]
        h=torch.autograd.grad(r[key].sum(),p,retain_graph=True)[0]
        print(name,key,'actual',round(float(y[key].detach()[0]),8),'expected',round(float(r[key].detach()[0]),8),'max_fwd',float((y[key].detach()-r[key].detach()).abs().max()), 'max_bwd',float((g-h).abs().max()))
