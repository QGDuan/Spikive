"""Controlled orthographic normal rays on measured U16 pairs. No photo, label or instance prediction."""
import numpy as np
from space19 import P,D,SCENES,TEACHERS,parents,as_f,obj,write,sha
def frame(q):
    w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    tx=np.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),1)
    ty=np.stack((2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)),1)
    n=np.cross(tx,ty)
    assert np.max(np.abs(np.linalg.norm(n,axis=1)-1))<1e-10
    return tx,ty,n
def dot(a,b):return (a*b).sum(1)
def run(sc,t):
    path=P/sc/(t+'.ply');info=obj(path.with_suffix('.json'))
    x=np.memmap(path,mode='r',dtype='<f4',offset=info['header'],shape=(info['n'],110))
    assert sha(x[:,:61])==info['geometry_sha']
    n=info['initial'];parents0,count=parents(P,sc,t,info,n)
    idx=parents0[n:]
    a=as_f(x[idx,:61]);b=as_f(x[n:,:61])
    first=frame(a[:,57:61])[2]
    u,v,second=frame(b[:,57:61])
    dq=b[:,:3]-a[:,:3]
    den=dot(first,second)
    good=np.abs(den)>1e-10
    position=(dot(dq,second)/np.where(good,den,1))[:,None]*first-dq
    assert np.max(np.abs(dot(position,second)[good]))<1e-7
    r2=(dot(position,u)/np.exp(b[:,55]))**2+(dot(position,v)/np.exp(b[:,56]))**2
    alpha=1/(1+np.exp(-a[:,54]))
    beta=np.exp(-.5*r2)/(1+np.exp(-b[:,54]))
    keep=good&(alpha>=1/255)&(beta>=1/255)&(alpha<.99)&(beta<.99)&((1-alpha)*(1-beta)>=1e-4)
    raw=alpha[keep]+beta[keep]
    A=alpha[keep]+(1-alpha[keep])*beta[keep]
    assert np.max(np.abs(A-(1-(1-alpha[keep])*(1-beta[keep]))))<1e-14
    delta=raw-A
    assert np.allclose(delta,alpha[keep]*beta[keep],rtol=1e-12)
    j=np.where(keep)[0][delta.argmax()]
    return dict(scene=sc,teacher=t,split=len(a),valid=int(keep.sum()),sum_error=delta.sum(),max_error=delta.max(),
        parent=int(idx[j]),child=int(j+n),a=alpha[j],b=beta[j],sum=alpha[j]+beta[j],combined=alpha[j]+(1-alpha[j])*beta[j])
if __name__=='__main__':
    write('optics',[run(s,t)for s in SCENES for t in TEACHERS])
