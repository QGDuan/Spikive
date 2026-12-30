"""Real SH basis ordered/signed exactly like GaussianNeurons/utils/math.py."""
import numpy as np, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent/'gsn-lab'
OLD=ROOT.parent/'gsn-interactive'
def sh(d,L=3):
    x,y,z=d.unbind(-1)
    base=[torch.full_like(x,.28209479177387814)]
    if L>=1:base.extend([-.4886025119029199*y,.4886025119029199*z,-.4886025119029199*x])
    if L>=2:
        a,b,c=x*x,y*y,z*z
        base.extend([1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*c-a-b),-1.0925484305920792*x*z,.5462742152960396*(a-b)])
    if L>=3:
        base.extend([-.5900435899266435*y*(3*a-b),2.890611442640553*x*y*z,-.4570457994644658*y*(4*c-a-b),.3731763325901154*z*(2*c-3*a-3*b),-.4570457994644658*x*(4*c-a-b),1.445305721320277*z*(a-b),-.5900435899266435*x*(a-3*b)])
    return torch.stack(base,-1)
def unit(d):return torch.nn.functional.normalize(d,dim=-1)
def check():
    from utils.math import eval_sh
    torch.manual_seed(97)
    d=unit(torch.randn(1000,3,dtype=torch.float64));w=torch.randn(1000,1,16,dtype=torch.float64)
    for L in range(4):
        s=sh(d,L)
        diff=(eval_sh(L,w,d).flatten()-(s*w[:,0,:s.size(1)]).sum(-1)).abs().max().item()
        print('SH check',L,diff);assert diff<1e-12
if __name__=='__main__':check()
