"""Reference every intervention against direct normalized vector operations."""
from fit19 import setup, ARMS, load, loss, torch, D, F, Path
import os,sys
from unittest.mock import patch
from core import renderer
from utils import set_device
from kernel19 import R
sys.path.insert(0,str(Path(os.environ['PROJECT'])/'tests'))
from test_fhgs_loss import _ray

def main():
    driver=setup()
    set_device('cuda')
    select, _=load()
    import fhgs19
    with patch.object(renderer,'GaussianRasterizer',fhgs19.GaussianRasterizer):
        for label,(mode,_) in ARMS.items():
            select(mode)
            diffs=[]
            for order in [(0,1,2),(2,0,1),(3,1,2),(2,3,1),(3,3,3),(0,3,3)]:
                for no_gt in (True,False):
                    for scale in ((.28,.37,.43),(.995,.25,.35)):
                        raw,o,_=_ray(scales=scale,order=order,zero_target=no_gt)
                        measured=loss(dict(rend_fgt_dist=o['gt'],rend_fcf_dist=o['cf'],valid_mass=o['mass']),label)
                        a=raw.flatten().double().clamp(max=.99)
                        f=F.normalize(a.new_tensor([[2.,0.,0.],[0.,3.,0.],[.4,.5,.3],[0.,0.,0.]])[list(order)],dim=1)
                        w=a*torch.cat((a.new_ones(1),(1-a).cumprod(0)[:-1]))*(f.norm(dim=1)>0)
                        z=w.sum()
                        if no_gt or z==0:
                            expected=z*0
                        elif mode==2:
                            u=w@f/z
                            expected=z.detach()*(1-u[0] if label=='mean' else .5*(u-a.new_tensor([1.,0.,0.])).square().sum())
                            if label=='vector2':expected=expected*z.detach()
                        else:
                            b=f[:,0]
                            penalty={0:2*torch.sigmoid(100*(.85-b)),1:torch.sigmoid(20*(.5-b)),3:1-b}[mode]
                            if label in ('conditional','paper_cond'):w=w*(z.detach()/z)
                            expected=(w*penalty*(1+(1-f@f.T).tril(-1)@w)).sum()
                        actual_grad=torch.autograd.grad(measured,raw)[0]
                        target_grad=torch.autograd.grad(expected,raw)[0]
                        diffs.append((float((measured.detach()-expected.detach()).abs()),float((actual_grad-target_grad).abs().max())))
            peak=torch.tensor(diffs).amax(0).tolist()
            print(label,len(diffs),'max_abs_loss',peak[0],'max_abs_derivative',peak[1],flush=True)
            assert max(peak)<8e-6
if __name__=='__main__':main()
