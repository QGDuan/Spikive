"""Build a hierarchy independently from one native frozen point field and its 3D graph."""
from pathlib import Path
import os, numpy as np,ctypes as ct,json,time,hashlib,sys
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parents[1]
tmp=Path(os.environ.get('SELF12_ROOT','/dev/shm/gsn12/self12'))
adj=Path(os.environ.get('SELF12_PHYSICAL','/dev/shm/gsn12/self12/physical'))
lib=ct.CDLL(str(tmp/'tree.so'))
tree=lib.make_tree;tree.argtypes=[ct.c_int]+4*[ct.c_void_p]+4*[ct.c_float]+2*[ct.c_int];tree.restype=ct.c_int
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read(sc,t):
    folder=root/f'ply/{sc}'
    m=json.loads((folder/(t+'.json')).read_text())
    n=m['n']
    a=np.memmap(folder/(t+'.ply'),dtype='<f4',mode='r',offset=m['header'],shape=(n,110))
    f=a[:,61:93].copy()
    assert sha(f)==m['feature_sha'] and sha(a[:,:61])==m['geometry_sha']
    c=np.clip(.5+.2820948*a[:,6:9],0.,1.)
    x=a[:,:3].copy()
    valid=np.linalg.norm(f,axis=1)>0
    g=np.fromfile(adj/(sc+'.adj'),'<u4').reshape(n,12);assert g.max()<n
    return x,f,c,valid,g,a
def sq(a,b):
    h=a-b;return np.einsum('...d,...d->...',h,h)
def get_edges(x,f,c,valid,g,a):
    n,k=g.shape
    da,df,dc=np.empty((3,n,k),dtype='f4')
    for q in range(0,n,32768):
        r=slice(q,q+32768)
        for u,v in ((da,x),(df,f),(dc,c)):
            u[r]=sq(v[r,None],v[g[r]])
    rad=np.sqrt(np.maximum(da[:,6],1.e-15))
    da=da/(rad[:,None]*rad[g]+1.e-14)
    j=np.arange(n)[valid]
    a0=np.random.default_rng(889).permutation(j)
    nullf=np.median(sq(f[j],f[a0]))
    nullc=np.median(sq(c[j],c[a0]))
    nbf=np.median(df[j,6])
    nbc=np.median(dc[j,6])
    a=max(1.e-12,np.sqrt(nullf*nbf))
    b=max(1.e-12,np.sqrt(nullc*nbc))
    return da,df,dc,a,b,nullf,nullc
def train(arg):
    sc,t,variants=arg
    tm=time.monotonic()
    x,f,c,valid,g,data=read(sc,t)
    n,k=g.shape
    da,df,dc,a,b,r,s=get_edges(x,f,c,valid,g,data)
    F=np.concatenate([f,c],axis=1)
    o=np.empty((2*n,10),dtype='f4')
    for v in variants:
        # local feature and intrinsic DC contrasts relative to a pooled within- and between-point scale
        p,cc,ea,ec,rho,loss,ward=variants[v]
        w=np.exp(-np.minimum(.5*(da+p*df/a+cc*dc/b),18))
        w[~valid,:]=0;w[~valid[g]]=0
        assert g.itemsize==4 and g.flags.c_contiguous and w.dtype==F.dtype=='f4' and F.flags.c_contiguous
        m=tree(n,F.ctypes.data,g.ctypes.data,w.ctypes.data,o.ctypes.data,float(ec)/s,float(ea)/r,rho,loss,ward,k)
        assert n<=m<2*n
        dest=tmp/f'{sc}_{t}_{v}.npy'
        np.save(dest,o[n:m])
        print(sc,t,v,n,round(m/n,3),*[round(float(z),4) for z in [a,b,r,s]],round(time.monotonic()-tm,2),flush=True)
variants={'A':(3,1,10,1,.6,1,False),'B':(1,3,4,6,.6,1,False)}
if __name__=='__main__':
    scenes=os.environ.get('SEL_SC','horse garden room truck lounge bonsai scan97 scan24').split()
    teachers=os.environ.get('SEL_T','sam1 sam2 dinov3 radio').split()
    v={k:variants[k]for k in sys.argv[1:]}
    with ProcessPoolExecutor(max_workers=int(os.environ.get('SEL_JOBS',5)))as pool:
        list(pool.map(train,[(sc,t,v)for t in teachers for sc in scenes]))
