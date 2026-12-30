"""Independent Graphdeco 3DGS paired-image audit. Only train files are used for map inference."""
from pathlib import Path
import sys,csv,json,hashlib,cv2,zlib,math
import numpy as np
from scipy.optimize import least_squares
L=Path(__file__).resolve().parent;N=L.parent
def read(p):return json.loads(p.read_bytes())
src=read(L/'source/tnt.json');idx=read(L/'source/tnt_index.json')
cal=read(N/'data/calibration.json');fits=read(L/'radial.json')
def load(s,nm):
    entry=f'tandt/{s.lower()}/images/{nm}'
    data=(L/'official'/s/'images'/nm).read_bytes()
    assert zlib.crc32(data)==idx[entry]['crc']
    x=cv2.imread(str(Path(cal[s]['root'])/nm),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    y=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    return x,y
def audit(s):
    m=cal[s];_,w,h,f,cx,cy,k=m['native']
    camera=src['cameras']['tandt/'+s.lower()+'/sparse/0/cameras.bin']['cameras'][0]
    assert camera['model']=='PINHOLE'
    iw,ih=camera['size']
    fx,fy,px,py=camera['params'];names=sorted(m['train'].values())
    x,y=load(s,names[0]);hh,ww=y.shape
    assert (h,w)==x.shape
    fy=fy*hh/ih;py=py*hh/ih
    fx=fx*ww/iw;px=px*ww/iw
    u,v=np.meshgrid(np.arange(ww),np.arange(hh))
    ax=(u+.5-px)/fx;ay=(v+.5-py)/fy
    r=ax**2+ay**2
    # Linear forward camera model. Fit just f and f·k to a separate set of raw→published correspondences.
    def grid(b):
        q=b[0]*(1+b[1]*r+b[2]*r*r)
        return np.stack((ax*q+cx-.5,ay*q+cy-.5),-1).astype('f4')
    def project(x,M):
        return cv2.remap(cv2.GaussianBlur(x,(3,3),.75),M,None,cv2.INTER_LINEAR)
    def shift(guess,first):
        M=grid(guess);equ=[];yraw=[]
        for nm in names[first::max(1,len(names)//12)][:12]:
            a,b=load(s,nm);t=project(a,M)
            corners=cv2.goodFeaturesToTrack(b,1800,.005,7,blockSize=5)
            to,ok,err=cv2.calcOpticalFlowPyrLK(b,t,corners,None,winSize=(17,17),maxLevel=2)
            back,ok2,err2=cv2.calcOpticalFlowPyrLK(t,b,to,None,winSize=(17,17),maxLevel=2)
            valid=(np.linalg.norm(back-corners,axis=(1,2))<.35)&(ok[:,0]>0)&(ok2[:,0]>0)&(err[:,0]<18)
            p=corners[valid,0];q=to[valid,0]
            rays=(p+.5-[px,py])/[fx,fy];moved=(q+.5-[px,py])/[fx,fy]
            rr=(rays**2).sum(1);rm=(moved**2).sum(1)
            sensor=moved*((1+guess[1]*rm+guess[2]*rm**2)*guess[0])[:,None]
            equ.append(np.stack([rays,rays*rr[:,None]],axis=2).reshape(-1,2));yraw.append(sensor.reshape(-1))
        X=np.concatenate(equ);Y=np.concatenate(yraw);b=np.array([guess[0],guess[0]*guess[1]])
        for i in range(5):
            wt=1./(1+((X@b-Y)/.6)**2)
            b=np.linalg.solve((X.T*wt)@X,(X.T*wt)@Y)
        return [float(b[0]),float(b[1]/b[0]),0.],len(Y)//2
    a,n=shift([f,k,0],0)
    methods={'archive':[f,k,0.],'tt_radial':fits[s]['fit'],'match_author_simple':a}
    stats={}
    test=names[1::max(1,len(names)//12)][:12]
    assert not set(test)&set(names[::max(1,len(names)//12)][:12])
    for label,opt in methods.items():
        M=grid(opt)
        valid=(M[:,:,0]>=1)&(M[:,:,0]<w-2)&(M[:,:,1]>=1)&(M[:,:,1]<h-2)
        per=[]
        for nm in test:
            x,y=load(s,nm);pred=project(x,M)
            err=pred.astype('f')-y.astype('f')
            per.append(float(10*np.log10(255**2/np.mean(err[valid]**2))))
        stats[label]=dict(coeff=opt,psnr=float(np.mean(per)),per=per,valid=float(valid.mean()))
    rec=dict(scene=s,published_K=camera['params'],published_size=[iw,ih],actual_size=[ww,hh],effective_K=[fx,fy,px,py],
             n_train_correspondences=n,eval_train_names=test,comparison=stats)
    (L/f'paired_{s}.json').write_text(json.dumps(rec,indent=1)+'\n')
    print(s,[ww,hh],n,[(k,round(b['psnr'],3),np.array(b['coeff']).round(5))for k,b in stats.items()],flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for k in sys.argv[1:] or ('Train','Truck'):audit(k)

