"""Symmetric differences at an off-axis ray, away from depth/order and opacity cutoffs."""
import math,torch
from types import SimpleNamespace
from core.renderer import render
from utils.math import getProjectionMatrix
from utils import set_device
from pathlib import Path
import csv
D=Path(__file__).resolve().parent

def main():
    set_device('cuda')
    torch.cuda.set_per_process_memory_fraction(950*2**20/torch.cuda.get_device_properties(0).total_memory)
    def dev(x):
        return torch.tensor(x,dtype=torch.float32,device='cuda')
    size=37;fov=math.pi*.5
    camera=SimpleNamespace(FoVx=fov,FoVy=fov,image_width=size,image_height=size,
        world_view_transform=torch.eye(4,device='cuda'),
        full_proj_transform=getProjectionMatrix(.2,100.,fov,fov).T.contiguous().cuda(),
        camera_center=dev([0.,0.,0.]),semantic=torch.zeros((32,size,size),device='cuda'))
    camera.semantic[0]=1.
    feat=torch.zeros((3,32),device='cuda')
    feat[:,:3]=dev([[1,0,0],[.3,.5,.4],[.5,-.2,.5]])
    params=dict(xyz=dev([[.032,-.022,1.45],[-.039,.023,1.8],[.013,.036,2.05]]),
        scale=dev([[.11,.16],[.13,.11],[.14,.18]]),
        quat=dev([[1,.15,.12,-.1],[1,-.13,.12,.07],[1,.1,-.07,.04]]),
        opacity=dev([[.39],[.32],[.43]]))
    for p in params.values():p.requires_grad_(True)
    def gather():
        pc=SimpleNamespace(get_xyz=params['xyz'],active_sh_degree=0,get_opacity=params['opacity'],
            get_scaling=params['scale'],get_rotation=torch.nn.functional.normalize(params['quat'],dim=-1),
            get_semantic=feat,get_snn_sh_weights=torch.zeros((3,16),device='cuda'),get_snn_thresholds=torch.zeros((3,1),device='cuda'))
        x=render(camera,pc,SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.),dev([0.,0.,0.]),
             override_color=torch.full((3,3),.5,device='cuda'))
        return torch.stack([x[k][0,18,18] for k in ['rend_fcf_dist','rend_fgt_dist']])
    y=gather()
    grads=[torch.autograd.grad(val,tuple(params.values()),retain_graph=True)for val in y]
    rows=[]
    with torch.no_grad():
        for i,(key,t) in enumerate(params.items()):
            g=torch.stack([x[i] for x in grads]).flatten(1).T
            h=1e-4 if key in ('xyz','scale') else 5e-4
            a=t.flatten()
            num=[]
            for j in range(a.numel()):
                v=a[j].clone()
                a[j]=v+h
                yp=gather()
                a[j]=v-h
                ym=gather()
                a[j]=v
                num.append((yp-ym)/(2*h))
            q=torch.stack(num)
            for k,ch in enumerate(['fcf','fgt']):
                for j in range(a.numel()):
                    rows.append(dict(param=key,channel=ch,j=j,backward=float(g[j,k]),numerical=float(q[j,k]),h=h))
                print(key,ch,'max_abs',float((q-g).abs()[:,k].max()),'relative_norm',float((q-g)[:,k].norm()/q[:,k].norm()))
    with (D/'metrics/finite.csv').open('w')as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
