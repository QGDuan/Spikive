"""Direction-projected squared gaps on the exact native family graph."""
from pathlib import Path
import os,sys,csv,json,hashlib,ctypes,argparse,tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
Z=D.parents[1]
RAM=Path(os.environ['LEARN18'])/'overlap'
STAGE=Path(os.environ['R'])/'stage'
PLY=RAM.parents[1]/'ply'
SCENES='scan97 scan24 room bonsai lounge horse garden truck'.split()
TEACHERS=['sam1','sam2','dinov3','radio']
def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)if isinstance(x,np.ndarray)else x).hexdigest()
def meta(p):return json.loads(p.with_suffix('.json').read_text())
def data(s,t):
    tag=s+'_'+t
    p=PLY/s/(t+'.ply');r=meta(p)
    assert r['arm']=='U16' and (r['scene'],r['teacher'])==(s,t)
    n=r['initial'];total=r['n']
    with p.open('rb') as f:
        props=[v.split()[-1]for v in f.read(r['header']).decode('ascii').splitlines()if v.startswith('property ')]
    assert len(props)==110 and props[:3]==['x','y','z']
    assert props[54:61]==['opacity','scale_0','scale_1','rot_0','rot_1','rot_2','rot_3']
    x=np.memmap(p,dtype='<f4',offset=r['header'],mode='r',shape=(total,110))
    assert sha(x[:,:61])==r['geometry_sha'] and sha(x[:,61:93])==r['feature_sha']
    parent=np.load(p.with_suffix('.parent.npy'),allow_pickle=False)
    assert sha(parent)==r['parent_sha'] and len(parent)==total
    assert np.array_equal(parent[:n],np.arange(n)) and np.bincount(parent).max()<=2 and parent.max()<n
    stage=meta(STAGE/tag)
    assert stage['feature']==sha(x[:n,61:93])
    a=np.fromfile(STAGE/(s+'.adj'),'<u4').reshape(n,12)
    assert sha(a)==stage['adj'] and a.max()<n
    return x,parent,a,r

def covariance(x,parent,n,logs):
    # Follow the decoder's exact float32 centre arithmetic, including its
    # original area/opacity convention. Keep these weights fixed in both arms.
    xyz=x[:n,:3].copy()
    ids=parent[n:]
    def mass(y):return np.exp(y[:,55].astype(float)+y[:,56])/(1.+np.exp(-y[:,54].astype(float)))
    a=mass(x[ids]);b=mass(x[n:]);r=b/(a+b+1e-35)
    assert np.isfinite(r).all() and (r>=0).all() and (r<=1).all()
    xyz[ids]=xyz[ids]+(x[n:,:3]-xyz[ids])*r[:,None]
    q=x[:,[58,59,60,57]]
    axes=Rotation.from_quat(q).as_matrix()[:,:,:2].transpose(0,2,1)*np.exp(logs.astype(float))[:,:,None]
    # Sum of weighted within-component covariance and between-component scatter.
    F=np.zeros((n,5,3),dtype='d')
    F[:,:2]=axes[:n]
    F[ids,:2]*=np.sqrt(1.-r)[:,None,None]
    F[ids,2:4]=axes[n:]*np.sqrt(r)[:,None,None]
    F[ids,4]=(x[n:,:3].astype(float)-x[ids,:3])*np.sqrt(r*(1.-r))[:,None]
    return xyz,F

def project(xyz,F,adj):
    lib=ctypes.CDLL(str(RAM/'edge18.so'))
    f=lib.edge18
    f.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4
    f.restype=ctypes.c_int
    n=len(xyz);out=np.empty((n,12),dtype='d')
    assert xyz.shape==(n,3) and F.shape==(n,5,3) and adj.shape==(n,12)
    assert xyz.dtype==np.float32 and F.dtype==np.float64 and adj.dtype==np.uint32
    args=(xyz,F,adj,out)
    assert all(v.flags.c_contiguous for v in args)
    assert f(n,*(v.ctypes.data for v in args))==0
    assert (out>=0).all()
    return out

def one(s,t,arm):
    tag=s+'_'+t
    directory=RAM if arm=='U16' else RAM/arm
    directory.mkdir(exist_ok=True)
    x,parent,adj,r=data(s,t);n=len(adj)
    logs=x[:,55:57]
    if arm=='pure':
        import scale_pack
        logs=scale_pack.read_scale(s,t,x,'pure')
    xyz,F=covariance(x,parent,n,logs)
    w=project(xyz,F,adj)
    lim=np.finfo('<f2').max
    u=np.minimum(w,lim).astype('<f2')
    assert np.isfinite(u).all()
    target=directory/(tag+'.npy')
    with tempfile.NamedTemporaryFile(dir=directory,delete=False)as f:
        np.save(f,u,allow_pickle=False)
    stage=Path(f.name)
    rec=dict(scene=s,teacher=t,arm=arm,n=n,total=len(parent),pairs=u.size,
          zero_count=int((w==0).sum()),underflow=int(((w>0)&(u==0)).sum()),
          clipped=int((w>lim).sum()),degenerate=int(np.isinf(w).sum()),
          code=sha(Path(__file__).read_bytes()),kernel=sha((D/'edge18.cc').read_bytes()),
          geometry=r['geometry_sha'],feature=r['feature_sha'],parent=sha(parent),adj=sha(adj),xyz=sha(xyz),
          log_scale=sha(logs),values=sha(u),file=sha(stage.read_bytes()))
    if target.exists():
        assert rec['file']==sha(target.read_bytes())
        stage.unlink()
    else:stage.replace(target)
    target.with_suffix('.json').write_text(json.dumps(rec,indent=1))
    print(tag,arm,u.shape,'clipped',rec['clipped'],'zero',rec['zero_count'],flush=True)
    return rec
def main():
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['U16','pure'])
    args=p.parse_args()
    if args.arm=='pure':
        import scale_pack
        scale_pack.scale_lock()
    with ThreadPoolExecutor(3)as pool:
        rows=list(pool.map(lambda x:one(*x,args.arm),[(s,t)for s in SCENES for t in TEACHERS]))
    dest=D/(args.arm+'.csv')
    if dest.exists():
        with dest.open()as f:assert list(csv.DictReader(f))==[{k:str(v)for k,v in row.items()}for row in rows]
    else:
        with dest.open('x',newline='')as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    print('validated',len(rows),'branches',sum(r['pairs']for r in rows),'edges',sum(r['clipped']for r in rows),'clipped')
if __name__=='__main__':main()
