"""Observe the receiving population through 15 training cameras. No inference traces or labels."""
import sys,os,time,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,scipy.sparse as sp
D=Path(os.environ["PULSE"]); OUT=Path(os.environ['OUT15'])
RAM=D.parent;Q=RAM/'feature';S=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'gsn-v15/pulse'))
import prepare,spatial12
spatial12.Z=RAM
from input5_geometry import workspace
from libs.colmap.colmap import read_cameras_binary,read_images_binary
K=2048
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def response(path,w,h,xy,peak,c,mass,detail=False):
    if path.suffix=='.npz':
        # Native SAM best-scoring single positive prompt, preserving repeated responses.
        with np.load(path)as f:
            assert (h,w)==tuple(f['shape'])
            masks=np.unpackbits(f['signal'],axis=-1)[...,:int(f['w'])]
            _,a,b=masks.shape
            col,row=f['xy'].T.astype(int)
            keep=masks[np.arange(len(row)),row.clip(0,a-1),col.clip(0,b-1)].astype(bool)
            score=f['quality'].clip(0,1)[keep];masks=masks[keep].reshape(-1,a*b)
    else:
        # Group the model's native frozen tokens on their own lattice. No RGB/other encoder.
        x=np.load(path).astype('f');r,a,b=x.shape
        x=x.reshape(r,-1).T
        x=spatial12.norm(x)
        x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
        z=np.arange(a*b).reshape(a,b)
        i=np.r_[z[1:].ravel(),z[:,1:].ravel()];j=np.r_[z[:-1].ravel(),z[:,:-1].ravel()]
        g=sp.csr_matrix((np.ones(len(i),'f'),(i,j)),shape=(a*b,a*b))
        labs,life=spatial12.tree(x,g+g.T);u,idx=np.unique(labs,return_inverse=True)
        masks=np.zeros((len(u),a*b),'u1');masks[idx.reshape(labs.shape),np.arange(a*b)]=1
        score=life[u]/(1+life[u])
    x,y=xy.T.astype('f');idx=np.minimum(a-1,(y+.5)*a/h).astype(int)*b+np.minimum(b-1,(x+.5)*b/w).astype(int)
    wt=mass*np.sqrt(np.minimum(10*peak,1));wt[c==0]=0
    B=sp.csr_matrix((wt,(c,idx)),shape=(K,a*b))
    B.eliminate_zeros()
    total=B.dot(np.ones(a*b,'f'))
    A=(B@sp.csr_matrix(masks.T,dtype='f')).toarray()/np.maximum(total[:,None],1e-8)
    keep=((A.max(0)>0)&(score>0))
    if detail:return A[:,keep],score[keep],masks[keep],idx,wt
    return (np.rint(255*A[:,keep].clip(0,1)).astype('u1'),total,score[keep])
def task(pair):
    sc,t=pair;tag=sc+'_'+t;dest=D/'out'/f'{tag}.npz'
    if dest.exists():return
    start=time.time();folder=D/'prepared'/tag
    (folder/'eval/rays').mkdir(exist_ok=True,parents=True)
    f,x=spatial12.readcloud(sc,t)
    obs=prepare.observe(sc,t,x,folder);obs.update(feature=sha(f),geometry=sha(x[:,:61]),scene=sc,teacher=t)
    p=np.load(RAM/f'ply/{sc}/{t}.parent.npy')
    codes=np.load(OUT/f'gsn-v16/compact/spread/{tag}.npz')['codes']
    assert len(codes)==p.max()+1 and np.array_equal(f[:len(codes)][p],f)
    c=codes[p];mass=(1./np.bincount(p)[p]).astype('f')
    obs.update(parent=sha(p),address=sha(codes))
    foldercam=workspace(sc)
    cams=read_cameras_binary(foldercam/'cameras.bin')
    frames={int(Path(i.name).stem):i for i in read_images_binary(foldercam/'images.bin').values()}
    series={};views=[]
    with np.load(folder/f'eval/rays/{sc}.npz')as rays:
        for i,(v,xy,pk)in enumerate(zip(obs['views'],rays['xy'],rays['peak'])):
            path=file(sc,t,v);cam=cams[frames[v].camera_id]
            # Retain the original 15 observation design for reproducibility.
            a,quality,masks,ix,w=response(path,int(cam.width),int(cam.height),xy,pk,c,mass,True)
            kept=(a.max(0)>0)&(quality>0)
            A=np.rint(a[:,kept].clip(0,1)*255).astype('u1')
            m=sp.csr_matrix((w,(c,ix)),shape=(K,masks.shape[1])).dot(np.ones(masks.shape[1],'f'))
            s=quality[kept]
            # One representative per mother, selected by visibility alone.
            nn=len(codes); j=np.arange(nn)
            if len(c)>nn:
                child=np.arange(nn,len(c))
                same=p[nn:]; better=w[child]>w[same]
                j[same[better]]=child[better]
            series[f'pos{i}']=ix[j].astype('i4')
            series[f'vis{i}']=np.rint(255*np.minimum(1,np.bincount(p,w,minlength=nn))).astype('u1')
            series[f'bits{i}']=np.packbits(masks[kept].T,axis=1)
            series['a'+str(i)]=A;series['s'+str(i)]=s;series['m'+str(i)]=m
            views.append(dict(scene=sc,teacher=t,view=int(v),source=hashlib.sha256(path.read_bytes()).hexdigest(),response=sha(A),votes=A.shape[1],mass=sha(m)))
    obs['train']=views
    assert len(views)==15
    with dest.with_suffix('.tmp').open('wb')as h:np.savez(h,**series)
    ref=json.loads((OUT/f'gsn-v19/train/checks/{tag}.json').read_bytes())
    assert obs==ref,(tag,[(k,str(v)[:450],str(ref[k])[:450]) for k,v in obs.items() if ref[k]!=v])
    (S/f'checks/{tag}.json').write_text(json.dumps(obs))
    dest.with_suffix('.tmp').replace(dest)
    (folder/f'eval/rays/{sc}.npz').unlink()
    print('project',tag,round(time.time()-start,2),dest.stat().st_size)
def file(s,t,v):return Q/(f'stim/{t}/{s}/{v}.npz' if t.startswith('sam') else f'grids/{t}/{s}/{v}.npy')
if __name__=='__main__':
    prepare.build();plan=prepare.PLAN
    tasks=[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in 'scan97 scan24 room bonsai lounge horse garden truck'.split()]
    with ThreadPoolExecutor(4)as pool:
        jobs=set()
        while tasks or jobs:
            for f in jobs.copy():
                if f.done():f.result();jobs.remove(f)
            for s,t in tasks.copy():
                if len(jobs)>=4:break
                if all(file(s,t,v).exists()for v in plan[s]['train']):
                    jobs.add(pool.submit(task,(s,t)));tasks.remove((s,t))
            time.sleep(1)
