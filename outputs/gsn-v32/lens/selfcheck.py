"""Cross-fitted essential geometry, raw pixel Sampson residual. The landmark map never enters the objective."""
from pathlib import Path
import numpy as np,json,sys,time,math
from scipy.spatial.transform import Rotation
L=Path(__file__).resolve().parent
def dot(a,b):return (a*b).sum(-1)
def rays(x,p,m):
    w,h,f,cx,cy,k=m
    fx=f*np.exp(p[0]);r0=(x-([cx,cy]+w*p[3:]))/fx
    d2=dot(r0,r0)
    k1,k2=p[1:3];q=np.ones_like(d2)
    for _ in range(7):
        z=d2*q*q
        q-=((1+z*(k1+z*k2))*q-1)/(1+z*(3*k1+5*z*k2)).clip(.12)
    uv=r0*q[...,None];z=dot(uv,uv)
    D=1+z*(3*k1+5*z*k2)
    # Inverse radial Jacobian by Sherman Morrison
    b=(2*k1+4*k2*z)/D.clip(.12)
    def deriv(g):
        g=g[:,:,:2]
        return q[...,None]*(g-(b*dot(uv,g))[...,None]*uv)
    return np.concatenate((uv,np.ones_like(z[...,None])),2),z,r0,deriv,fx
def system(p,m,pts,R,T):
    # Relative rotation and translation direction are free nuisance variables per pair.
    v,r,xd,da,f=rays(pts[:,:,:2],p,m);u,s,yd,db,_=rays(pts[:,:,2:],p,m)
    y=v@R.transpose(0,2,1)
    t=T[:,None,:]
    g=np.cross(t,y);h=np.cross(u,t)
    a=da(h@R);b=db(g)
    sigma=(dot(a,a)+dot(b,b)).clip(1e-10)**.5
    scale=f/sigma*1280/m[0]
    res=dot(g,u)*scale
    A=dot(a,v[:,:,:2]);B=dot(b,u[:,:,:2])
    c=np.stack([-dot(a,xd)-dot(b,yd),-A*r-B*s,-A*r*r-B*s*s],-1)
    rot=np.cross(y,h);tr=np.cross(y,u)
    tr=tr-dot(tr,t)[...,None]*t
    jac=np.concatenate((rot,tr,c,-(a+b)*m[0]/f),2)*scale[:,:,None]
    return res,jac
def optimize(p,m,pts,R,T,train,active=(),steps=22):
    p=p.copy();R=R.copy();T=T.copy()
    n=len(R);I=np.eye(6)[None]
    for it in range(steps):
        z,J=system(p,m,pts,R,T)
        robust=max(.72,3*(.74**it))
        w=(train/(1+(z/robust)**2))**.5
        J=J*w[...,None];z=z*w
        a=J[:,:,:6];at=a.transpose(0,2,1)
        A=at@a+I*(120. if it<4 else 3.)
        b=at@(-z[...,None])
        inv=np.linalg.inv(A)
        if active and it>=3:
            c=J[:,:,6:][:,:,list(active)]
            ct=c.transpose(0,2,1);cross=at@c
            proj=ct-cross.transpose(0,2,1)@inv@at
            lhs=(proj@c).sum(0);rhs=-(proj@z[...,None]).sum(0)
            dp=np.linalg.solve(lhs+np.eye(len(active))*8,rhs)[:,0]
            dp*=min(1.,.027/(np.abs(dp).max()+1.e-12))
            trial=p.copy();trial[list(active)]+=dp
            trial=np.clip(trial,[-.42,-.46,-.28,-.04,-.04],[.42,.25,.28,.04,.04])
            dp=trial[list(active)]-p[list(active)];p=trial
            b-=cross@dp[:,None]
        step=(inv@b)[:,:,0]
        step*=np.minimum(1.,.20/(np.linalg.norm(step,axis=1,keepdims=True)+1e-8))
        R=Rotation.from_rotvec(step[:,:3]).as_matrix()@R
        T+=step[:,3:];T/=np.linalg.norm(T,axis=1,keepdims=True)
    return p,R,T
def summary(r):
    if not len(r):return None
    return dict(n=len(r),median=float(np.median(r)),p80=float(np.percentile(r,80)),inlier_rate=float((r<1).mean()),bounded_mae=float(np.minimum(r,2).mean()))
def run(s):
    t=time.monotonic();data=np.load(L/(s+'.npz'));pts=data['points'];valid=data['valid'];R=data['R'];T=data['T'];m=data['model']
    n=len(pts);w,h,f,cx,cy,k=m;raw=np.array([0.,k,0.,0.,0.])
    radius=np.linalg.norm(pts.reshape(n,-1,2,2)-[cx,cy],axis=-1).max(2)/np.hypot(w/2,h/2)
    split=(np.arange(pts.shape[1])[None]%3==2)
    # Pair fold is a window of the acquisition trajectory. Shared frames are possible at the boundary.
    folds=np.argsort(np.argsort(data['i']))%3
    out=dict(model=list(m),pairs=n,correspondences=int(valid.sum()),arms={})
    for key,start,active in [('raw',raw*0,()),('archived',raw,()),('f_k1',raw,(0,1)),('f_k1_k2_pp',raw,tuple(range(5)))]:
        residual=np.zeros(valid.shape);pars=[]
        for fold in range(3):
            tr=folds!=fold;te=~tr
            p=start.copy()
            if active:p,_,_=optimize(p,m,pts[tr],R[tr],T[tr],valid[tr],active)
            pars.append([float(f*math.exp(p[0])),p[1],p[2],float(cx+w*p[3]),float(cy+w*p[4])])
            _,R1,T1=optimize(p,m,pts[te],R[te],T[te],(valid&~split)[te],steps=17)
            residual[te]=abs(system(p,m,pts[te],R1,T1)[0])
        g=valid&split
        out['arms'][key]=dict(params=pars,all=summary(residual[g]),center=summary(residual[g&(radius<.45)]),
           outer=summary(residual[g&(radius>=.72)]),per_pair=[summary(r[j])for r,j in zip(residual,g)])
    (L/f'{s}.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(s,'test',int(g.sum()),'median / outer (width1280)',[[round(d['all']['median'],3),round(d['outer']['median'],3)if d['outer']else None]for d in out['arms'].values()],
          'f,k',np.round(np.median(out['arms']['f_k1']['params'],axis=0)[:2],4),'base',np.round([f,k],4),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)

