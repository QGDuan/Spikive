"""Inspect a real training view in the checkout. No RGB update or checkpoint write."""
import torch
from core.renderer import render
from core.optimization.losses import LossComputer
from non_diff_mechanism import _C
from directional import cameras, mkcam, from_ply, setup_device, sha, SimpleNamespace, read, np, Image, Path
from kernel19 import R, digest
from torch.nn.functional import interpolate

def inspect():
    driver=setup_device()
    torch.cuda.set_per_process_memory_fraction(3800*2**20/torch.cuda.get_device_properties(0).total_memory)
    sc='scan97'
    root,inputs,train,held,teachers,photos=cameras(sc)
    for v in teachers[:1]:
        with Image.open(root/'images_undistorted'/inputs[v][0]) as im: a=np.array(im.convert('RGB'),dtype='u1')
        assert sha(a)==photos[v]['sha']
        gt=torch.tensor(a,device='cuda').permute(2,0,1).contiguous().float().div_(255)
        camera=mkcam(root,inputs[v])
        camera.gt_image_cuda=lambda:gt
        pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
        for t in ('sam1','dinov3'):
            src=Path('/dev/shm/gsn18/ply')/sc/(t+'.ply')
            m=from_ply(src,3)
            for k in ('_xyz','_rotation','_scaling','_features_dc','_features_rest','_opacity'):
                getattr(m,k).requires_grad_(True)
            grid=np.load((R if t.startswith('sam') else Path('/dev/shm/gsn18/feature'))/'grids32'/t/sc/f'{v}.npy')
            camera._semantic_cuda_cache=interpolate(torch.tensor(grid,device='cuda')[None],size=gt.shape[1:],mode='bilinear',align_corners=False)[0].contiguous()
            output=render(camera,m,pipe,torch.zeros(3,device='cuda'))
            obj=LossComputer(.2,0.,.05)(output,camera,1)
            print(t,v,'binary',digest(Path(_C.__file__)),'rgb',sha(output['render'].detach().cpu().numpy()),'alpha',sha(output['rend_alpha'].detach().cpu().numpy()))
            print('maps',*[ (k, int((~torch.isfinite(output[k])).sum()),float(output[k].detach().mean())) for k in ('rend_fcf_dist','rend_fgt_dist')])
            for key in ('feature_cf','feature_gt','rgb','total'):
                g=torch.autograd.grad(obj[key],m._opacity,retain_graph=True)[0]
                print(key,'loss',float(obj[key].detach()),'nonfinite',int((~torch.isfinite(g)).sum()),'gradnorm',float(g.norm()))
            obj['total'].backward()
            print('nonfinite',[(k,int((~torch.isfinite(getattr(m,k).grad)).sum()))for k in ('_xyz','_rotation','_scaling','_features_dc','_features_rest','_opacity')])
            assert not m._semantic.requires_grad and m._semantic.grad is None
            del output,obj,m
if __name__=='__main__':inspect()
