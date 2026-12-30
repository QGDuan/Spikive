"""Append camera traces to the certified 15. Keep physical rows and frozen feature hashes fixed."""
from bank30 import *
import ctypes as ct,time
from scipy.special import expit
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
ray=ct.CDLL(str(F0/'surface.so')).accumulate6
ray.argtypes=[ct.c_void_p]*2+[ct.c_int]*4+[ct.c_double]*4+[ct.c_void_p]*8;ray.restype=ct.c_longlong
def ptr(x):
 assert x.flags.c_contiguous
 return x.ctypes.data
def grow(s):
 out=M/f'rays/{s}.json'
 if out.exists():return
 cfg=js(root(s)/'input.json');meta=js(K/f'ply/{s}/sam2.json');n=meta['n']
 a=np.memmap(K/f'ply/{s}/sam2.ply',mode='r',dtype='<f4',offset=meta['header'],shape=(n,110))
 assert digest(a[:,:61])==meta['geometry_sha']
 xyz=a[:,:3].copy()
 axes=Rotation.from_quat(a[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(a[:,55:57].astype(float))[:,None,:]
 opacity=expit(a[:,54].astype(float))
 def render(v):
    c=cfg['cameras'][str(v)]
    w,h=c['size'];fx,fy,cx,cy=c['K'];R=np.array(c['R']).reshape(3,3);t=np.array(c['T'])
    with Image.open(K/f'rgb/{s}/images_undistorted/{v}.png')as image:rgb=np.asarray(image.convert('RGB'))
    assert rgb.shape==(h,w,3) and digest(rgb)==c['rgb_sha']
    rgb=np.ascontiguousarray(rgb[1::2,1::2])
    pos=xyz@R.T+t
    mat=np.ascontiguousarray(np.column_stack([pos,axes[:,:,0]@R.T,axes[:,:,1]@R.T,opacity]),dtype='f8')
    order=np.argsort(pos[:,2],kind='stable').astype('i4')
    centre=np.ascontiguousarray(-t@R,dtype='f8');stats=np.zeros(4,'f8')
    mass,peak,quality=np.zeros((3,n),'f4');xy=np.ones((n,2),'<u2')
    m=ray(ptr(mat),ptr(order),n,w,h,2,fx,fy,cx-.5,cy-.5,ptr(a),ptr(centre),ptr(rgb),ptr(mass),ptr(peak),ptr(quality),ptr(stats),ptr(xy))
    assert m>0 and stats[2]<=1.000001 and np.isclose(stats[0],mass.sum(dtype='f8'),rtol=1e-6)
    assert (xy[:,0]<w).all()and(xy[:,1]<h).all()and(peak<=mass).all()
    return xy,peak
 views=dense[s]['train']
 with np.load(F0/f'eval/rays/{s}.npz')as z:
    assert z['views'].tolist()==views[:15]
    x,p=z['xy'],z['peak']
    assert digest(x)==js(Q/f'metrics/lift/{s}.json')['xy']
 with ThreadPoolExecutor(5)as pool:rx,rp=zip(*pool.map(render,views[15:]))
 xy=np.concatenate([x,np.stack(rx)]);peak=np.concatenate([p,np.stack(rp)])
 np.savez(K/f'eval/rays/{s}.npz',views=views,xy=xy,peak=peak)
 def support(z):
    count=(z>0).sum(0)
    return dict(covered=int((count>0).sum()),multi=int((count>1).sum()),median=float(np.median(count)))
 save(out,dict(scene=s,n=n,train=views,xy=digest(xy),peak=digest(peak),old=support(p),dense=support(peak),feature=meta['feature_sha']))
 print(s,n,support(p),support(peak),flush=True)
if __name__=='__main__':
 for s in scenes:
    for i in range(1800):
        if (K/f'input/{s}.json').exists():break
        time.sleep(1)
    grow(s)

