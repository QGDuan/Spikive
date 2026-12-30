"""Training-only, conservative sparse geometry and opacity-invariant FHGS gradient.

A fixed camera tracks point j in image i. COLMAP z is optical-axis depth
in the scene coordinate system (not Euclidean ray range, not necessarily m).
Under w -> k*w, Lgt is degree one, Lpair is degree two. Use mass as a
detached visibility weight while differentiating through the denominator.
No target mask, test IoU or evaluation click enters this code.
"""
import csv
from pathlib import Path
import numpy as np
import torch

OUT=Path(__file__).resolve().parents[1]

def conditional(A,F,C):
    # For all rays with A>0, the numerical value is the original objective.
    # Exclude undefined background and retain raw gradient below numerical floor.
    norm=A.clamp_min(1.e-5)
    g=norm.detach()/norm
    return (F*g).mean(),(C*g.square()).mean()

def geometry(A,D,Z,W):
    # W normalized per training frame. Bounded influence of depth outliers.
    # Depth supervision is downweighted at low opacity without an incentive
    # to reduce coverage. A finite zero-valued fallback for a missing surface.
    D=torch.nan_to_num(D,posinf=0,neginf=0)
    rel=(D-Z)/Z.clamp_min(1.e-5)
    depth=(W*A.detach()*.05*torch.log1p((rel/.05).square())).sum()
    coverage=(W*(1.-A).square()).sum()
    return depth,coverage

class Support:
    def __init__(self,tr,sc,version):
        self.geo=version in ('input','geo','clean')
        self.mass=version in ('input','mass','clean')
        self.index={};self.records=[]
        self.sc=sc;self.version=version
        self.dest=OUT/f'metrics/support_{version}_{sc}.csv'
        self.used=0
        self.clamped=0
        data=np.load(OUT/f'metrics/input5_{sc}.npz')
        cams={c.image_name:c for c in tr.cameras.ready_cameras('train')}
        try:
            for j,name in enumerate(data['names']):
                if name not in cams:continue
                c=cams[name]
                s=slice(*data['ptr'][j:j+2])
                w=data['w'][s]
                if len(w)<1 or not w.sum()>0:continue
                w=w/np.sum(w)
                uv=data['uv'][s].astype('int64')
                z=data['z'][s]
                assert np.array_equal(data['dim'][j],[c.image_width,c.image_height])
                assert np.isfinite(z).all() and np.all(z>0) and np.all(w>=0)
                # Tiny physical bias from principal point mismatch would leak into supervision.
                assert abs(data['K'][j,2]-.5*c.image_width)<.01 and abs(data['K'][j,3]-.5*c.image_height)<.01
                assert np.max(np.abs(c.camera_center.cpu().numpy()-data['centers'][j]))<1.e-3
                self.index[name]=tuple(torch.as_tensor(x,device='cuda') for x in
                      [uv[:,1]*c.image_width+uv[:,0],z.astype('f4'),w.astype('f4')])
        finally:data.close()
        if self.geo and not self.index:raise ValueError('No real SfM depths in this scene')
        self.base=tr.loss_computer
        tr.loss_computer=self
    def __call__(self,pkg,cam,t):
        result=self.base(pkg,cam,t)
        A=pkg['rend_alpha']
        D=pkg['surf_depth']
        if self.mass:
            gt,cf=conditional(A,pkg['rend_fgt_dist'],pkg['rend_fcf_dist'])
            gt,cf=.025*gt,.025*cf
            # Compute the same forward value and a mass-invariant differential.
            result['total']=result['total']+(gt-result['feature_gt'])+(cf-result['feature_cf'])
            result.update(feature_gt=gt,feature_cf=cf)
        if cam.image_name in self.index:
            self.used+=1
            idx,z,w=self.index[cam.image_name]
            a=A.reshape(-1)[idx];d=D.reshape(-1)[idx]
            dep,cov=geometry(a,d,z,w)
            if self.geo:result['total']=result['total']+.03*dep+.02*cov
            if t%100==0 or t==1:
                values=torch.stack((dep,cov,(a*w).sum(),((a>=.5)*w).sum(),
                                 ((d-z).abs()/z).median(),(A>=.5).float().mean())).detach().cpu().tolist()
                if not np.isfinite(values).all():raise ValueError('invalid support')
                rec=dict(scene=self.sc,arm=self.version,step=t,view=cam.image_name,points=len(z))
                rec.update(zip(('robust_depth','uncovered','opacity','support','relative_median','full_support'),values))
                with self.dest.open('a' if self.records else 'w',newline='') as f:
                    wr=csv.DictWriter(f,list(rec))
                    if not self.records:wr.writeheader()
                    wr.writerow(rec)
                self.records.append(rec)
        return result
    def summary(self):
        return dict(geometry=self.geo,conditional=self.mass,views=len(self.index),frames=self.used,
                    terms=['0.03 * robust depth','0.02 * coverage'] if self.geo else [])

def test():
    for dev in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        w=torch.tensor([.2,.1,.4],device=dev,dtype=torch.float64,requires_grad=True)
        a=w.sum();F=1.2*w[0]+.5*w[1];C=w[0]*w[1]+.3*w[0]*w[2]
        b,d=conditional(a,F,C)
        g,=torch.autograd.grad(b+d,w,retain_graph=True);h,=torch.autograd.grad(F+C,w)
        assert abs(float((w.detach()*g).sum()))<1e-9 and float((w.detach()*h).sum())>0
        assert torch.allclose((w*h).sum(),F+2*C)
        a=torch.tensor([.3,.6,.4],device=dev,requires_grad=True)
        z=torch.tensor([2.,2.,2.],device=dev);d=torch.tensor([1.,2.,3.],device=dev,requires_grad=True)
        dep,cov=geometry(a,d,z,w.detach())
        ga,gd=torch.autograd.grad(dep+cov,(a,d))
        assert (ga<0).all() and gd[0]<0 and gd[1]==0 and gd[2]>0
        assert torch.allclose(dep,geometry(a,d*47,z*47,w.detach())[0])
        print(dev,'mass derivative before/after',float(w.detach()@h),float(w.detach()@g),'scale/gradient checks passed')

if __name__=='__main__':test()
