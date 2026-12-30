"""Calibrate TT against independent train tracks in the existing world gauge. No foreground information."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from selfcheck import *
import csv,cv2
N=L.parent
def read(p):return json.loads(p.read_bytes())
cal=read(N/'data/calibration.json')
Z=N.parent/'gsn-v29'
TT=[k for k in cal if read(Z/'extended/metrics/maps.json')['d_'+k]['group']=='TT']
def cameras(s):
    cams=read(Path((_sp_data + '/gsn-v26/sam2'))/s/'camera.json')['cameras']
    cams.update(read(Z/"frontier/objects/unused.json")["d_"+s])
    cams.update(read(N/'data'/('d_'+s)/'camera_final.json')['cameras'])
    cfg=cal[s];names=list(cfg['train'])
    r=np.array([cams[k]['R']for k in names]).reshape(-1,3,3);t=np.array([cams[k]['T']for k in names])
    return np.array(names,dtype=int),r,t
def data(s):
    m=cal[s];_,w,h,f,cx,cy,k=m['native'];_,rw,rh,fx,fy,px,py=m['rect']
    rows=np.load(N/'data'/('d_'+s)/'extra_final.npz')
    ids,R,T=cameras(s)
    look=np.full(20000,-1,dtype=int);look[ids]=np.arange(len(ids))
    vid=look[rows['obs_view']];assert vid.min()>=0
    p=rows['xyz'].astype(float);a=np.repeat(np.arange(len(p)),rows['tracks'])
    uv=(rows['obs_uv'].astype(float)+.5-[px,py])/[fx,fy]
    measured=uv*((1+k*dot(uv,uv))*f)[:,None]
    return np.array([f,f*k,0.]),p,a,rows['obs_offsets'][:-1],R[vid],T[vid],measured
def solve(s):
    init,X,I,off,R,T,A=data(s)
    n=len(X);b=init.copy()
    rng=np.random.default_rng(3280);hold=rng.random(n)<.2
    train=~hold;inside=hold[I];err=[];snap=[]
    def acc(x):return np.add.reduceat(x,off,axis=0)
    for it in range(6):
        P=(R@X[I,:,None])[...,0]+T
        rays=P[:,:2]/P[:,2:]
        d2=dot(rays,rays);q=np.stack((np.ones(len(P)),d2,d2*d2),1)
        pred=rays*(q@b)[:,None];res=A-pred
        err.append(np.sqrt(dot(res,res)))
        if it==5:break
        dx=((R[:,:2]-rays[:,:,None]*R[:,2:])/P[:,2:,None])
        wx=(q@b)[:,None,None]*dx+((2*b[1]+4*b[2]*d2)[:,None,None]*rays[:,:,None])@(rays[:,None]@dx)
        wk=rays[:,:,None]*q[:,None]
        # Small residuals remain quadratic. Rare bad correspondences get bounded influence.
        v=1/np.sqrt(1+dot(res,res)/1.2**2)
        J=np.concatenate((wx,wk,res[:,:,None]),axis=2)
        M=acc((J.transpose(0,2,1)@J)*v[:,None,None])
        elim=np.linalg.inv(M[:,:3,:3]+np.eye(3)*1e-8)@M[:,:3,3:]
        H=M[:,3:,3:]-M[:,3:,:3]@elim
        H=H[train].sum(0)
        delta=np.linalg.solve(H[:3,:3],H[:3,3])if 0<it<4 else np.zeros(3)
        vtrain=elim[:,:,3]-(elim[:,:,:3]@delta)
        X+=vtrain
        b+=delta
        snap.append([float(b[0]),float(b[1]/b[0]),float(b[2]/b[0])])
    return snap[-1],dict(fit=int(train.sum()),test=int(hold.sum()),base=summary(err[1][inside]),candidate=summary(err[-1][inside]),iterations=snap)
def score(s,p):
    d=np.load(L/(s+'.npz'));m=d['model'];f=m[2]
    a=np.array([math.log(p[0]/f),p[1],p[2],0.,0.])
    pts=d['points'];valid=d['valid'];R=d['R'];T=d['T']
    split=(np.arange(pts.shape[1])[None]%3==2);g=valid&split
    _,r,t=optimize(a,m,pts,R,T,valid&~split,steps=17)
    radius=np.linalg.norm(pts.reshape(len(R),-1,2,2)-m[3:5],axis=-1).max(2)/np.hypot(m[0]/2,m[1]/2)
    res=abs(system(a,m,pts,r,t)[0])
    return dict(all=summary(res[g]),outer=summary(res[g&(radius>=.72)]),center=summary(res[g&(radius<.45)]))
def main():
    cases={}
    for s in TT:
        p,v=solve(s);base=read(L/(s+'.json'))['arms']['archived']
        q=score(s,p);_,w,h,f,cx,cy,k=cal[s]['native']
        rad=np.linspace(0,math.hypot(w/2,h/2)/f,1024)
        delta=rad*(p[0]*(1+p[1]*rad**2+p[2]*rad**4)-f*(1+k*rad**2))
        valid=np.min(1+3*p[1]*rad**2+5*p[2]*rad**4)>0
        selected=bool(valid and v['candidate']['median']<v['base']['median'] and q['all']['median']<base['all']['median'] and q['outer']['median']<base['outer']['median'])
        cases[s]=dict(initial=[f,k,0.],fit=p,selected=selected,epipolar=q,track_reprojection=v,max_shift_px=float(abs(delta).max()))
        print(s,selected,np.round(p,5),round(abs(delta).max(),3),*[round(x['median'],4)for x in (v['base'],v['candidate'],base['all'],q['all'],base['outer'],q['outer'])],flush=True)
    (L/'radial.json').write_text(json.dumps(cases,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()

