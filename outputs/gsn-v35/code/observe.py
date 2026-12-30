"""A single geometric support and a single point order for FHGS appearance, surface lift and W14."""
from common35 import *
import ctypes as ct,time
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from PIL import Image
import torch
import base8
base8.TMP=Path('/dev/shm/gsn9/general')
import general9_local as local
local.b.plan=local.R.plan=plan;local.R.TMP=K/'input';local.TMP=K/'eval';local.b.j.HERE=K
torch.set_num_threads(1)
ray=ct.CDLL(str(K/'surface.so')).accumulate6
ray.argtypes=[ct.c_void_p]*2+[ct.c_int]*4+[ct.c_double]*4+[ct.c_void_p]*8;ray.restype=ct.c_longlong
def ptr(x):
    assert x.flags.c_contiguous;return x.ctypes.data
def grow(s):
    target=K/'ply'/s
    if (target/'sam2.json').exists():return
    deadline=time.time()+1300
    while not (K/f'input/{s}.json').exists():
        if time.time()>deadline:raise TimeoutError(s)
        time.sleep(.75)
    begin=time.monotonic()
    cfg=js(root(s)/'input.json');before=js(root(s)/'sam2.json')
    a=np.memmap(root(s)/'sam2.ply',mode='r',dtype='<f4',offset=before['header'],shape=(before['n'],110))
    assert digest(a[:,:61])==before['geometry_sha']
    xyz=a[:,:3].copy();n=len(xyz)
    z=cKDTree(xyz).query(xyz,k=13,workers=2)[1].astype('<u4')
    keep=z!=np.arange(n)[:,None];keep[:,-1]=keep[:,:-1].sum(1)<12
    adj=z[keep].reshape(n,12)
    assert not (adj==np.arange(n)[:,None]).any()
    adj.tofile(K/f'eval/{s}.adj')
    axes=Rotation.from_quat(a[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(a[:,55:57].astype(float))[:,None,:]
    opacity=expit(a[:,54].astype(float))
    def render(v):
        c=cfg['cameras'][str(v)]
        w,h=c['size'];fx,fy,cx,cy=c['K'];R=np.array(c['R']).reshape(3,3);t=np.array(c['T'])
        with Image.open(K/f'rgb/{s}/images_undistorted/{v}.png')as image: rgb=np.asarray(image.convert('RGB'))
        assert rgb.shape==(h,w,3) and digest(rgb)==c['rgb_sha']
        rgb=np.ascontiguousarray(rgb[1::2,1::2])
        pos=xyz@R.T+t
        mat=np.ascontiguousarray(np.column_stack([pos,axes[:,:,0]@R.T,axes[:,:,1]@R.T,opacity]),dtype='f8')
        order=np.argsort(pos[:,2],kind='stable').astype('i4')
        centre=np.ascontiguousarray(-t@R,dtype='f8');stats=np.zeros(4,'f8')
        mass,peak,quality=np.zeros((3,n),'f4');xy=np.ones((n,2),'<u2')
        m=ray(ptr(mat),ptr(order),n,w,h,2,fx,fy,cx-.5,cy-.5,ptr(a),ptr(centre),ptr(rgb),ptr(mass),ptr(peak),ptr(quality),ptr(stats),ptr(xy))
        assert m>0 and stats[2]<=1.000001 and np.isclose(stats[0],mass.sum(dtype='f8'),rtol=1e-6)
        assert (xy[:,0]<w).all() and (xy[:,1]<h).all() and (peak<=mass).all()
        u=np.sqrt((-np.expm1(-mass))*peak.clip(0,1))*quality.clip(0,1)
        return xy,peak,np.rint(u*255).astype('u1'),dict(view=v,visible=int((peak>0).sum()),mae=stats[3],mass=stats[0])
    views=plan[s]['train']
    with ThreadPoolExecutor(4)as pool:
        x,p,q,proof=zip(*pool.map(render,views))
    xy=np.stack(x);peak=np.stack(p);surface=np.stack(q,axis=1)
    np.savez(K/f'eval/rays/{s}.npz',views=views,xy=xy,peak=peak)
    np.savez(K/f'models/surface_{s}.npz',surface=surface)
    del x,p,q,z,keep,axes
    print('geometry',s,n,round(time.monotonic()-begin,2),flush=True)
    with torch.no_grad():
        basis,ledger=local.moment('sam2',s)
        f=local.lift('sam2',s,basis)
    target.mkdir(parents=True,exist_ok=True)
    np.savez(target/'basis.npz',**basis,views=views,mu=basis['mean'])
    with open(root(s)/'sam2.ply','rb')as raw:header=raw.read(before['header'])
    assert len(f)==n and digest(header+a.tobytes())==before['ply_sha']
    tmp=target/'sam2.part';out=target/'sam2.ply'
    with tmp.open('wb')as stream:
        stream.write(header)
        for i in range(0,n,32768):
            block=a[i:i+32768].copy();block[:,61:93]=f[i:i+32768];block.tofile(stream)
    tmp.replace(out)
    aa=np.memmap(out,mode='r',dtype='<f4',offset=len(header),shape=(n,110))
    assert np.array_equal(aa[:,:61],a[:,:61]) and np.array_equal(aa[:,93:],a[:,93:]) and np.array_equal(aa[:,61:93],f)
    meta=dict(scene=s,teacher='sam2',n=n,header=len(header),bytes=out.stat().st_size,ply_sha=digest(out.read_bytes()),feature_sha=digest(f),geometry_sha=before['geometry_sha'],xyz_sha=digest(xyz),sh_degree=3,frozen=True,path=f'{s}/sam2.ply')
    info=dict(**meta,prior=before['ply_sha'],geometry_equal=True,adj=digest(adj),peak=digest(peak),surface=digest(surface),xy=digest(xy),projection=digest(basis['W']),valid=int(np.count_nonzero(np.linalg.norm(f,axis=1))),views=ledger,geometry=proof,seconds=time.monotonic()-begin)
    save(Q/f'metrics/lift/{s}.json',info)
    save(target/'sam2.json',meta)
    print('field',s,n,info['valid'],round(info['seconds'],2),flush=True)
def job(s):
    try:grow(s)
    except Exception:
        import traceback
        print(s,traceback.format_exc(),flush=True)
if __name__=='__main__':
    chosen=sys.argv[1:] or scenes
    with ProcessPoolExecutor(3)as pool:list(pool.map(job,chosen))
    assert all((K/f'ply/{s}/sam2.json').exists()for s in chosen)
