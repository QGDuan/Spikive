"""Independent checks of observation isolation, integrated surface and boundary votes."""
import ctypes as ct
from pathlib import Path
import json,os,sys,subprocess,tempfile,time,zipfile
import numpy as np
from PIL import Image
from teacher6 import Teacher6,SURFACE,ROOT,sha,BASE
from archive5 import rebuild
from dtu_scene import inputs,render,build
from stage5 import SCENES
def vote_check(teacher,tmp,fn):
    rng=np.random.default_rng(1234)
    n=teacher.n
    with zipfile.ZipFile(teacher.path) as z:
        for name in ('rbf','relay'):
            base=next(k for k in z.namelist()if k.endswith(f'/{teacher.scene}_{name}.bin'))
            v=np.frombuffer(z.read(base),'<u4')
            assert v[0]==n
            row=v[2:3+n];edges=v[3+n:]
            assert len(edges)==v[1] and len(edges)==row[-1]
            indices=rng.integers(0,len(edges),size=4096)
            src=np.searchsorted(row,indices,'right')-1
            dst=edges[indices]>>12
            src=np.r_[src,rng.integers(0,n,size=1024)].astype('i4')
            dst=np.r_[dst,rng.integers(0,n,size=1024)].astype('i4')
            buf=__import__('zlib').decompress(z.read(next(k for k in z.namelist() if k.endswith('/tokens.bin'))))
            ref=np.empty((len(src),4),'u4')
            fn(buf,src.ctypes.data,dst.ctypes.data,len(src),ref.ctypes.data)
            ab=teacher.pair(src,dst);ba=teacher.pair(dst,src)
            assert np.array_equal(ab['yes'],ba['reverse_yes'])
            assert np.array_equal(ab['weight'],ba['reverse_weight'])
            for k in ['same','split','co','n_eff']:
                assert np.allclose(ab[k],ba[k])
            assert np.all(ab['same']+ab['split']<=ab['co']+1e-8)
            assert np.all(ab['n_eff']<=len(teacher.views)+1e-8)
            folds=[teacher.pair(src,dst,f)for f in [0,1]]
            for i,part in enumerate(folds):
                assert np.array_equal(part['yes'],ref[:,i*2])
                assert np.array_equal(part['weight'],ref[:,i*2+1])
            for k in ab:
                if k!='n_eff':assert np.allclose(ab[k],folds[0][k]+folds[1][k])
            nu=teacher.node(src[:512]);mask=teacher.pair(src[:512],src[:512])
            assert not mask['split'].any()
            assert np.all(nu['n_eff']<=nu['visible']+1e-7)
            # Verify empty confidence and scalar broadcasting.
            for k,q in teacher.pair(int(src[0]),dst[:8]).items():
                assert np.allclose(q[0],ab[k][0])
            assert np.array_equal(teacher.pair(int(src[0]),int(dst[0]))['yes'],ab['yes'][0])
            for i in [-1,teacher.n]:
                try:teacher.pair(i,dst[:1])
                except ValueError:pass
                else:raise AssertionError('out of bounds index accepted')
    return 10240

def check_photo(t,tmp,renderfun):
    """Cross-check one preselected training camera using original Python CPU renderer.
    Use FHGS's own SH routine and independently sum each channel and cell in NumPy.
    """
    c=dict(t.cfg)
    for key in ['workspace','input_path','project']:c[key]=Path(c[key])
    path=Path(tmp)/f'{t.scene}.ply'
    with zipfile.ZipFile(t.path)as z:raw=rebuild(z)
    path.write_bytes(raw);c['model']=str(path)
    scene,f,views=inputs(c);path.unlink()
    assert sha(f.tobytes())==t.meta['feature_sha256']
    from utils.math import eval_sh
    ply=np.frombuffer(raw,dtype='<f4',offset=raw.index(b'end_header\n')+11).reshape(t.n,110)
    index=0;view=t.views[index]
    assert view not in t.meta['eval_views']
    v=next(v for v in views if int(Path(v[0]).stem)==view)
    name,w,h,K,R,translation=v
    photo=np.asarray(Image.open(c['workspace']/'images_undistorted'/name).convert('RGB'))[1::2,1::2].reshape(-1,3)/255.
    _,_,rows=render(renderfun,scene,v,2,True)
    w=rows['w']
    ids=rows['id'];pix=rows['pix']
    peak=np.zeros(t.n,'f4');np.maximum.at(peak,ids,w)
    mass=np.bincount(ids,weights=w,minlength=t.n)
    assert np.array_equal(peak,t.peak[index]) and np.array_equal(mass.astype('f4'),t.mass[index])
    sh=np.concatenate((ply[:,6:9,None],ply[:,9:54].reshape(-1,3,15)),axis=2).astype('f8')
    dirs=scene[0]+R.T@translation
    dirs=dirs/np.maximum(1e-12,np.linalg.norm(dirs,axis=1,keepdims=True))
    colors=np.maximum(0.,eval_sh(3,sh,dirs)+.5)
    rgb=np.stack([np.bincount(pix,weights=w*colors[ids,d],minlength=len(photo))for d in range(3)],1)
    mae=np.abs(rgb.clip(0,1)-photo).mean(1)
    score=np.bincount(ids,weights=w*(1-mae[pix]),minlength=t.n)/np.maximum(mass,1e-30)
    err=float(np.abs(score-t.photo[index]).max())
    assert err<1e-6,err
    return dict(camera=view,hits=len(rows),pixel_mae=float(mae.mean()),max_quality_delta=err)

def main():
    import zlib
    with tempfile.TemporaryDirectory(dir=SURFACE.parent)as td:
        td=Path(td);f=td/'observer.cpp';lib=td/'observer.so'
        f.write_text('''#include "temporal.cpp"
extern "C" void verify6(const u8* b,const int *s,const int *d,int n,u32* ret){
 for(int i=0;i<n;i++){
   auto v=Observer(b,s[i]).get(d[i]);
   for(int j=0;j<2;j++){*ret++=v.yes[j]; *ret++=v.weight[j];}
 }
}
''')
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-I',str(BASE.parent/'gsn-adaptive/code'),str(f),'-o',str(lib)],check=True)
        fn=ct.CDLL(str(lib)).verify6
        fn.argtypes=[ct.c_char_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p];fn.restype=None
        renderfun=build(td);res=[]
        for sc in sys.argv[1:]or SCENES:
            t=Teacher6(sc).load_surface()
            # All training queries exclude original held-out fold cameras.
            assert set(t.views)==set(t.success['online']['views'])
            assert not set(t.views).intersection(t.meta['eval_views'])
            count=vote_check(t,td,fn)
            checks=check_photo(t,td,renderfun)
            out=dict(scene=sc,views=t.views,excluded=t.meta['eval_views'],contacts=count,**checks)
            res.append(out)
            print(out,flush=True)
        if not sys.argv[1:]:
            (ROOT/'logs/teacher6_independent.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
