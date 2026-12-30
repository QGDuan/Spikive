"""Independent generic convex optimizer cross-check of calibration without data access."""
import numpy as np
from scipy.optimize import minimize
from solver23 import fit,value
def verify():
    g=np.random.default_rng(102)
    values=[]
    for n in [15,18,24,44]:
        for j in range(10):
            m=g.normal(size=(n,64,11))
            m[:,:,10]+=m[:,:,2]*.7
            m[j%4::3,:,10]-=m[j%4::3,:,2]*1.8
            m[:,:,10]+=.2*m[:,:,7]-.8*m[:,:,9]
            u=m.transpose(0,2,1)@m
            h=u/u[:,-1:,-1:]
            a=np.arange(n)<15
            z=h.mean(0)
            reg=np.maximum(np.diag(z)[:-1],1.e-12)/n
            for mode in [True,False]:
                x,d=fit(h,a,mode)
                groups=[h[a].mean(0),h[~a].mean(0)] if mode and (~a).any() else [z]
                obj=lambda y: y[-1]+reg@(y[:-1]**2)
                bounds=[(None,None)]*6+[(0,None)]*4+[(None,None)]
                constraints=[{'type':'ineq','fun':lambda y,r=r:y[-1]-value(r,y[:-1])}for r in groups]
                sl=minimize(obj,np.zeros(11),bounds=bounds,constraints=constraints,method='SLSQP',options={'ftol':1.e-13,'maxiter':500})
                assert sl.success,sl
                loss=max(value(r,x)for r in groups)+reg@(x**2)
                assert abs(loss-sl.fun)<1.e-8
                values.append(abs(loss-sl.fun))
    print(len(values),'calibrations, max discrepancy',max(values))
if __name__=='__main__':verify()
