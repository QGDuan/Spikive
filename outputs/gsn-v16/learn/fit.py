"""Parent-measure quantization of directed synaptic fingerprints.
Only corresponding frozen teachers' training-only fits enter the loss.
No query, target, GT or test view is opened in this process.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,ctypes,hashlib,json,os,subprocess,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
import scipy.sparse as sp

L=Path(__file__).resolve().parent
V=L.parents[1]/'gsn-v14'
T=L.parents[1]/'gsn-v15'
R=Path('/dev/shm/gsn16/learn')
R.mkdir(exist_ok=True,parents=True)
K=2048
SC='scan97 scan24 room bonsai lounge horse garden truck'.split()
MODELS='sam1 sam2 dinov3 radio'.split()
def sha(x):return hashlib.sha256(np.ascontiguousarray(x) if isinstance(x,np.ndarray) else x).hexdigest()
def read(path):return json.loads(path.read_text())
def load(sc,t):
    tag=sc+'_'+t
    p=V/'ply'/sc/t
    m=read(p.with_suffix('.json'))
    n=m['n']
    ply=np.memmap(p.with_suffix('.ply'),mode='r',offset=m['header'],dtype='<f4',shape=(n,110))
    f=ply[:,61:93].copy()
    assert m['scene']==sc and m['teacher']==t and sha(f)==m['feature_sha']
    prev=read(V/'models/scale14'/(tag+'.json'))
    clock=read(V/'models/time12'/(tag+'.json'))
    assert prev['feature']==clock['feature_sha']==m['feature_sha']
    if not (R/(tag+'.gain')).exists():subprocess.run(['node',L/'read14.cjs',R,sc,t],check=True)
    c=np.fromfile(R/(tag+'.idx'),'<u2')
    w=np.fromfile(R/(tag+'.gain'),'u1')
    assert sha(c)==prev['idx'] and sha(w)==prev['W']
    nxt=T/'ply'/sc/t
    m15=read(nxt.with_suffix('.json'))
    parent=np.load(nxt.with_suffix('.parent.npy'))
    assert sha(parent)==m15['parent_sha'] and m15['source']==m['ply_sha']
    assert np.array_equal(parent[:n],np.arange(n)) and np.bincount(parent).max()<=2
    assert len(c)==n and np.array_equal(c>0,np.linalg.norm(f,axis=1)>0)
    d={'scene':sc,'teacher':t,'n':n,'n_dense':len(parent),'feature':sha(f),'parent':sha(parent),
       'native':{'idx':sha(c),'W':sha(w)},'time':clock['w']}
    weights=[w.reshape(K,K)]
    obs=np.empty((n,4),np.uint16)
    obs[:,0]=c
    for j,kind in enumerate(('X','I'),1):
        path=T/'refit'/kind/'models'/tag
        entry=read(path.with_suffix('.json'))
        assert entry['packed']==sha(path.with_suffix('.npz').read_bytes())
        a=entry['weights']
        assert a['scene']==sc and a['teacher']==t and entry['feature']==a['feature']
        assert a['feature']==(m['feature_sha'] if j==1 else sha(f[parent]))
        if j==2:assert a['geometry']==m15['geometry_sha']
        with np.load(path.with_suffix('.npz'))as z:source,v=z['codes'],z['gain']
        assert sha(source)==a['idx'] and sha(v)==a['W']
        d[kind]={'feature':a['feature'],'idx':a['idx'],'W':a['W'],'packed':entry['packed']}
        weights.append(v.reshape(K,K))
        obs[:,j]=source[:n]
        if j==2:
            assert len(source)==len(parent)
            obs[:,3]=source[:n]
            obs[parent[n:],3]=source[n:]
        else:assert len(source)==n
    assert np.all((obs>0)==(c[:,None]>0))
    f/=np.maximum(1.e-20,np.linalg.norm(f,axis=1,keepdims=True))
    return obs,f,weights,d

def response(w,mass):
    # Normalized inner products of directed outgoing and incoming response profiles.
    a=w.astype('f4')/255
    a[:,0]=a[0,:]=0
    u=a@(mass[:,None]*a.T)+a.T@(mass[:,None]*a)
    r=1/np.sqrt(np.maximum(u.diagonal(),1.e-16))
    u*=r[:,None];u*=r[None,:]
    return u
def membership(z):
    return sp.csr_matrix((np.ones(len(z),'f4'),(np.arange(len(z)),z)),shape=(len(z),K))
def views(obs):
    # With one or two descendants per parent this is exactly inverse multiplicity.
    A,B,C,D=(membership(c) for c in obs.T)
    return A,B,(C+D)*.5
def freq(H):
    a=np.asarray(H.sum(axis=0)).ravel().astype('f4')
    a[0]=0
    return a
def projection(z,views):
    Z=membership(z)
    mass=freq(Z)
    # Missing features are not a gigantic response class. Zero has no mass.
    M=sp.diags((mass>0).astype('f4')/np.maximum(mass,1))@Z.T
    R=[(M@h).tocsr() for h in views]
    return M,R,mass
def train(obs,f,W,d,steps):
    z=obs[:,0].copy(); H=views(obs)
    ks=[response(w,freq(h)) for w,h in zip(W,H)]
    # Put each input on the same scale using its train-cloud total scatter.
    prior=freq(H[0]).sum()
    scat=lambda n:np.float32(max(1.e-5,n))
    fm=f.sum(0,dtype=np.float64)/prior
    F=scat(1-fm@fm)
    spread=[]
    for r,(k,h) in enumerate(zip(ks,H)):
        a=freq(h)/prior
        diag=np.float32(1.)
        if r==2:
            diff=(obs[:,2]!=obs[:,3])
            l,b=obs[diff,2],obs[diff,3]
            diag-=.5*np.sum(1-k[l,b])/prior
        spread.append(scat(diag-a@(k@a)))
        k/=spread[-1]*len(ks)
    d.update(scatters=[float(v)for v in [F,*spread]],lloyd=[])
    lib=ctypes.CDLL(str(R/'assign.so'))
    lib.step.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*10;lib.step.restype=None
    for step in range(steps+1):
        M,proj,mass=projection(z,H)
        centroid=(M@f)/F
        cost=(centroid**2).sum(1)*F
        tables=[];choices=[]
        for A,k in zip(proj,ks):
            u=A@k
            cost+=np.asarray(A.multiply(u).sum(1)).ravel()
            tables.append(u)
            # Find overlapping addresses. A[c,r]*mass[c] is the exact overlap.
            if step<steps:
                overlap=(A.toarray()*mass[:,None]).T.copy()
                idx=np.arange(K)
                ids=[]
                for i in range(2):
                    p=overlap.argmax(1)
                    val=overlap[idx,p]
                    ids.append(np.where(val>0,p,0));overlap[idx,p]=0.
                choices.append(np.stack(ids,axis=-1))
        score=float(np.dot(mass.astype('f8'),cost)/prior)
        diag={'step':step,'explained':score,'changed_from_U14':int((z!=obs[:,0]).sum()),'active':int((mass>0).sum())}
        if d['lloyd']:assert score+1e-5>=d['lloyd'][-1]['explained']
        d['lloyd'].append(diag)
        if step==steps:break
        out=np.empty_like(z)
        cand=np.ascontiguousarray(choices,dtype=np.uint16)
        args=[z,obs,cand,cost,*tables,f,centroid,out]
        assert all(a.flags.c_contiguous for a in args)
        assert all(a.dtype==np.float32 for a in args[3:-1])
        lib.step(len(z),*[a.ctypes.data for a in args])
        diag['moves']=int((z!=out).sum())
        assert np.array_equal(out==0,z==0)
        if diag['moves']==0:break
        z=out
    return z,proj,mass


def project(A,w):
    # Evaluate both directions without explicitly materializing an n^2 matrix.
    return (A@(A@w).T).T

def rank(x,mass):
    # CDF mid-ranks for tied positive-mass rows are assigned collectively.
    _,idx=np.unique(x,return_inverse=True)
    grouped=np.bincount(idx,weights=mass)
    return ((np.cumsum(grouped)-.5*grouped)/grouped.sum())[idx].astype('f4')

def profile(w,mass):
    # Each row already excludes the direct self-contact.
    gram=w@(mass[:,None]*w.T)
    norm=np.sqrt(np.maximum(gram.diagonal(),1.e-12))
    return np.clip(gram/(norm[:,None]*norm[None,:]),0,1)

def prune(y,mass,timing):
    v=(255*y).round().clip(0,255).astype('u1')
    # Reuse V14's physical hard-stop floor and fixed identity contact.
    b,u,c,g,_=timing
    a=np.arange(256)/255.
    score=a*a/(a*a+(1-a)**2)
    dead=(b+u*(2*(.75*score+.25)-1)+c+g<-1e-5)&(a<.5)
    v[dead[v]]=0
    np.fill_diagonal(v,(mass>0).astype('u1')*255)
    v[0,:]=0;v[:,0]=0
    return v

def recover(W,z,f,H,timing):
    M,projection_matrices,mass=projection(z,H)
    avg=np.zeros((K,K),'f4')
    pow2=np.zeros_like(avg)
    for A,w in zip(projection_matrices,W):
        raw=w.astype('f4')/255
        avg+=project(A,raw)
        pow2+=project(A,raw*raw)
    avg/=len(W);pow2/=len(W)
    # Raw conditional co-response, without the response completion operator.
    plain=prune(avg,mass,timing)
    # Intervene where low effective reach and low repeatability suggest censoring.
    strength=pow2@mass
    area=avg@mass
    unresolved=(1-strength/np.maximum(area,1.e-12)).clip(0,1)
    depth=rank(strength,mass)
    w=avg.copy();np.fill_diagonal(w,0)
    support=(profile(w,mass)*profile(w.T,mass))**.5
    center=M@f
    smooth=(avg@(mass[:,None]*center))/np.maximum(area[:,None],1.)
    diversity=rank(1-(smooth*center).sum(1),mass)
    drop=((1-depth)*unresolved)*diversity
    y=avg+drop[:,None]*(support-avg)
    y[mass==0,:]=0;y[:,mass==0]=0
    out=prune(y,mass,timing)
    trace={'mean_W':sha(plain),'spread':sha(diversity),'reliability':sha(drop),
           'mean_correction':float(np.average(drop,weights=mass)),
           'power':sha(strength),'changes_from_mean':int(np.sum(out!=plain))}
    return plain,out,trace

def save(path,z,W,d):
    path.parent.mkdir(exist_ok=True,parents=True)
    d=d.copy()
    d.update(idx=sha(z),W=sha(W),density=float((W>0).mean()))
    with path.with_suffix('.tmp').open('wb')as fp:
        np.savez_compressed(fp,codes=z,gain=W.ravel())
    d['packed']=sha(path.with_suffix('.tmp').read_bytes())
    path.with_suffix('.tmp').replace(path.with_suffix('.npz'))
    path.with_suffix('.tmp').write_text(json.dumps(d,indent=1))
    path.with_suffix('.tmp').replace(path.with_suffix('.json'))
def one(args):
    sc,t,ablate=args
    tag=sc+'_'+t
    start=time.monotonic()
    obs,f,W,d=load(sc,t)
    d['files']={name:sha((L/name).read_bytes())for name in ['fit.py','assign.cc','read14.cjs']}
    steps=5
    z,_,_=train(obs,f,W,d,steps)
    H=views(obs)
    plain,final,trace=recover(W,z,f,H,d['time'])
    prev=obs[:,0].copy()
    def store(path,kind,cs,gain):
        info=d|dict(type=kind,steps=steps,changed_address=int(np.sum(cs!=prev)),
                    changed_weight=int(np.sum(gain!=W[0])))
        if kind=='complete':info['recovery']=trace
        save(path/tag,cs,gain,info)
    store(L/'models','complete',z,final)
    if ablate:
        # Train-only intermediate interventions for replay.py. No scores enter fitting.
        static,_,_=recover(W,prev,f,H,d['time'])
        store(R/'static','static',prev,static)
        store(R/'plain','plain',z,plain)
        store(R/'native','native',prev,W[0])
    print(tag,'elapsed',round(time.monotonic()-start,2),'s',d['lloyd'][-1],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes',nargs='+',choices=SC,default=SC)
    parser.add_argument('--teachers',nargs='+',choices=MODELS,default=MODELS)
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--ablate',action='store_true')
    a=parser.parse_args()
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-march=native','-shared','-fPIC',L/'assign.cc','-o',R/'assign.tmp'],check=True)
    (R/'assign.tmp').replace(R/'assign.so')
    for sc in a.scenes:
        if any(not (R/(sc+'_'+t+suffix)).is_file() for t in a.teachers for suffix in ('.idx','.gain')):
            subprocess.run(['node',L/'read14.cjs',R,sc,*a.teachers],check=True)
    jobs=[(s,t,a.ablate) for s in a.scenes for t in a.teachers]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(one,jobs))
