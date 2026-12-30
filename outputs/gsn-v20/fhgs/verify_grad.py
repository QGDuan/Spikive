"""Finite-difference the raw front-to-back objective, independently of CUDA."""
import json,math,numpy as np
from fit20 import setup,Lab,torch,D,BATCH

def main():
    driver=setup()
    lab=Lab()
    # Both rows share this ray in a one-item pool. Activated daughters replace
    # the parent after iteration 600. No direct supervision is used here.
    n=5
    rgba=np.array([[.2,.3,.8,.13],[.4,.7,.2,.35],[.4,.2,.1,.52],
               [.8,.5,.2,.17],[.2,.9,.5,.28]],dtype='f4')
    target=np.array([.31,.22,.49],dtype='f2')
    paths=np.zeros((n,4),'i4')
    paths[:,0]=np.arange(n)
    paths.view('f4')[:,1]=rgba[:,3]
    paths.view('f2')[:,4:7]=rgba[:,:3]
    expected=np.zeros((1,4),'i4')
    expected[0,1]=n;expected.view('f2')[0,4:7]=target
    rules=np.zeros((n,4),'i4')
    rules[:,0]=[0,0,0,600,600]
    rules[:,1]=[30001,600,30001,30001,30001]
    rules[:,2]=[0,1,2,1,1]
    rules.view('f4')[:,3]=.6
    dev=lambda a:torch.tensor(a,device='cuda')
    ray,path,rule=map(dev,[expected,paths,rules])
    C=paths.view('f2')[:,4:7].astype(float)
    alpha=rgba[:,3].astype(float)
    rng=np.random.default_rng(20)
    start=rng.uniform(-.008,.008,(n,4)).astype('f4')
    report=[]
    for k in [5,599,600,601,14900,15001,30000]:
        x=dev(np.stack([start,start]))
        g=torch.zeros((2,n,8),device='cuda')
        log=torch.zeros((30000,2,4),device='cuda')
        # Use one ray, avoiding unordered float summation in this check.
        lab.learn(ray,path,rule,k,1,1,x,g,log)
        assert g.abs().sum()==0
        actual=x.cpu().numpy()
        rate=.15*(.05+.95*math.cos(k*math.pi/60000)**2)
        for arm in range(2):
            z=start.astype(float)
            if arm==1 and k==600:z[3:]=[list(start[1,:3])+[0]]*2
            ids=[0,1,2] if arm==0 or k<600 else [0,2,3,4]
            def forward(z):
                a=alpha*(1+z[:,3])
                weights=np.zeros(n)
                trans=1.
                for i in ids:
                    weights[i]=a[i]*trans
                    trans*=1-a[i]
                residual=target-weights@(C+z[:,:3])
                q=48/255**2
                return q*math.sqrt(1+np.dot(residual,residual)/q),weights
            _,w=forward(z)
            eps=1e-5
            grad=np.zeros_like(z)
            for i in range(n):
                for j in range(4):
                    dz=np.zeros_like(z);dz[i,j]=eps
                    grad[i,j]=(forward(z+dz)[0]-forward(z-dz)[0])/(2*eps)
            predicted=z-rate*(grad+w[:,None]*np.array([1,1,1,.25])*z)/(1+w[:,None])
            diff=np.abs(predicted-actual[arm])
            assert diff.max()<1.e-7,(arm,k,diff)
            report.append(dict(arm=arm,step=k,actual_active=len(ids),max_update_error=float(diff.max()),
                               valid_opacity_derivatives=int(np.count_nonzero(grad[:,3]))))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
