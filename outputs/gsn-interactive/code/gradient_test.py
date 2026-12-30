"""Three overlapping surfels, fixed visibility. Compare native CUDA and central differences."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from cuda_check import mkcam

def run():
    from core.renderer import GaussianRasterizer,GaussianRasterizationSettings
    import non_diff_mechanism
    print(non_diff_mechanism._C.__file__)
    cam=mkcam(None,('0.png',65,65,[52.,52.,32.5,32.5],np.eye(3),np.zeros(3)))
    def tensor(x):return torch.tensor(x,dtype=torch.float32,device='cuda')
    gt=torch.zeros((32,65,65),device='cuda')
    gt[0]=1
    rs=GaussianRasterizationSettings(65,65,.625,.625,tensor([0,0,0]),1.,cam.world_view_transform,cam.full_proj_transform,0,cam.camera_center,False,False)
    rast=GaussianRasterizer(rs,gt)
    xyz=tensor([[0,0,2],[0,0,2.2],[0,0,2.5]])
    semantic=torch.zeros((3,32),device='cuda')
    semantic[:,:2]=tensor([[1.,0.],[.6,.8],[0.,1.]])
    def render(alpha):
        return rast(means3D=xyz,means2D=torch.zeros_like(xyz),opacities=alpha.reshape(-1,1),semantic_feature=semantic,colors_precomp=torch.zeros_like(xyz),scales=tensor([[.57,.57]]*3),rotations=tensor([[1,0,0,0]]*3),snn_sh_weights=tensor([[0]*16]*3),snn_thresholds=tensor([[0.]]*3))[2]
    a=tensor([.2,.3,.4]).requires_grad_(True)
    def eval_at(alpha,ch):
        m=render(alpha)[ch]
        return m[32,32] if ch!=10 else m.mean()
    rows=[]
    for ch in [7,8,9]:
        L=eval_at(a,ch)
        grad,=torch.autograd.grad(L,a)
        step=.001
        with torch.no_grad():
            finite=[float(eval_at(a+d,ch)-eval_at(a-d,ch))/(2*step) for d in torch.eye(3,device=a.device)*step]
        rows.append(dict(channel=ch,loss=L.item(),gradient=grad.tolist(),numeric=finite,max_abs_error=float(np.max(abs(grad.cpu().numpy()-np.array(finite))))))
    gt.zero_()
    info=dict(terms=rows,zero_teacher_finite=bool(torch.isfinite(render(a)[7:10]).all().item()))
    print(info)
    Path(sys.argv[1]).write_text(json.dumps(info,indent=2))
if __name__=='__main__':run()
