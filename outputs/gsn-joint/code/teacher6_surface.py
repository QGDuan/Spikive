"""Re-render only V5 token cameras. CPU camera parallelism, never opens an evaluation photo."""
from teacher6 import Teacher6,SURFACE,ROOT,sha
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from archive5 import rebuild
from dtu_scene import inputs,HERE
import numpy as np
import ctypes as ct, subprocess, sys, tempfile, os, zipfile, json, time
from PIL import Image
def build(folder):
    lib=Path(folder)/'surface.so'
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-I',str(HERE),str(Path(__file__).with_suffix('.cpp')),'-o',str(lib)],check=True)
    f=ct.CDLL(str(lib)).accumulate6;p=ct.c_void_p
    f.argtypes=[p,p]+[ct.c_int]*4+[ct.c_double]*4+[p]*7
    f.restype=ct.c_longlong
    return f
def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data
def collect(sc,fun,folder,workers,arm='relief',dest=SURFACE,appearance='original'):
    start=time.perf_counter()
    t=Teacher6(sc,arm);n=t.n
    with zipfile.ZipFile(t.path)as z:
        raw=rebuild(z)
    ply=np.frombuffer(raw,dtype='<f4',offset=raw.index(b'end_header\n')+11).reshape(n,110)
    model=Path(folder)/f'{sc}.ply'
    model.write_bytes(raw)
    c=dict(t.cfg)
    for k in ['workspace','input_path','project']:c[k]=Path(c[k])
    c['model']=str(model)
    (xyz,axes,op),f,views=inputs(c)
    model.unlink()
    assert sha(f.tobytes())==t.done['feature_sha256']
    assert np.array_equal(ply[:,61:93],f)
    assert all(np.isfinite(ply[:,i]).all()for i in range(61))
    assert t.success['cfg']['model']['sh_degree']==3 and not t.success['cfg']['model']['white_background']
    if appearance!='original':
        assert arm=='relief' and dest.resolve()!=SURFACE.resolve()
        from teacher6 import BASE as source
        from render6_apply import apply,digest
        previous=ply
        ply=ply.copy()
        with np.load(source/'models'/f'aligned_dc_relief_{sc}.npz')as fdc:
            ply[:,6:9]=fdc['dc'].reshape(-1,3)
        if appearance=='consensus':
            apply(sc,ply)
            check=json.loads((ROOT/'render/direction_manifest.json').read_text())[sc][appearance]
            assert digest(ply)==check['after']
        elif appearance!='calibrated':raise ValueError(appearance)
        assert np.array_equal(previous[:,54:],ply[:,54:]) and np.array_equal(previous[:,:6],ply[:,:6])
    appearance_sha=sha(ply)
    cameras={int(Path(v[0]).stem):v for v in views}
    assert len(cameras)==len(views)
    m,peak,quality=np.zeros((3,len(t.views),n),np.float32)
    def frame(args):
        i,view=args
        assert view not in t.meta['eval_views']
        name,w,h,K,R,translation=cameras[view]
        with Image.open(c['workspace']/'images_undistorted'/name)as im:
            assert im.size==(w,h)
            pixels=np.ascontiguousarray(np.asarray(im.convert('RGB'))[1::2,1::2,:])
        pos=xyz@R.T+translation
        mat=np.ascontiguousarray(np.column_stack([pos,axes[:,:,0]@R.T,axes[:,:,1]@R.T,op]),dtype='f8')
        order=np.argsort(pos[:,2],kind='stable').astype('i4')
        centre=np.ascontiguousarray(-translation@R,dtype='f8')
        stats=np.zeros(4,'f8')
        count=fun(ptr(mat),ptr(order),n,w,h,2,K[0],K[1],K[2]-.5,K[3]-.5,
                 ptr(ply),ptr(centre),ptr(pixels),ptr(m[i]),ptr(peak[i]),ptr(quality[i]),ptr(stats))
        assert count>=0 and stats[2]<=1.000001
        assert np.all((quality[i]>=0)&(quality[i]<=1)) and np.all((peak[i]>=0)&(peak[i]<=m[i]))
        assert np.isclose(stats[0],m[i].sum(dtype='f8'),rtol=1e-6)
        assert np.isclose(stats[0]-stats[1],np.sum(m[i]*quality[i],dtype='f8'),rtol=1e-6)
        quant=np.rint(np.where(peak[i]>.0005,peak[i],0.)/.1*255).clip(0,255).astype('u1')
        delta=np.abs(quant.astype('i4')-t.conf[i])
        assert delta.max()<=1,(sc,view,int(delta.max()),int(np.count_nonzero(delta)))
        return dict(view=view,pixels=len(pixels)*pixels.shape[1],contacts=int(count),mass=stats[0],
                    weighted_quality=1-stats[1]/stats[0],rgb_mae=stats[3],peak_mismatch=int(np.count_nonzero(delta)),
                    visible=int((peak[i]>0).sum()),saturated=int((peak[i]>=.1).sum()),photo_rgb_sha256=sha(pixels))
    with ThreadPoolExecutor(max_workers=workers)as pool:checks=list(pool.map(frame,enumerate(t.views)))
    if appearance!='original':
        with np.load(SURFACE/(sc+'.npz'))as z:
            assert z['views'].tolist()==t.views and np.array_equal(z['sum'],m)and np.array_equal(z['max'],peak)
            abs_change=float(np.mean(np.abs(z['quality']-quality),dtype='f8'))
    dest.mkdir(exist_ok=True,parents=True)
    tmp=dest/f'.{sc}.{os.getpid()}.npz'
    np.savez(tmp,sum=m,max=peak,quality=quality,views=np.array(t.views,'i4'))
    tmp.replace(dest/f'{sc}.npz')
    meta=dict(scene=sc,n=n,arm=arm,views=t.views,excluded=t.meta['eval_views'],feature_sha256=t.done['feature_sha256'],
              model_sha256=t.done['model_sha256'],token_sha256=t.done['token_sha256'],surface_sha256=sha((dest/f'{sc}.npz').read_bytes()),
              seconds=time.perf_counter()-start,cameras=checks)
    tag='' if arm=='relief' else arm+'_'
    if appearance!='original':
        tag+=appearance+'_'
        meta.update(appearance=appearance,appearance_sha256=appearance_sha,exact_geometry=True,quality_delta_mae=abs_change)
    (ROOT/'logs'/f'teacher6_{tag}{sc}.json').write_text(json.dumps(meta,indent=2))
    print(sc,n,round(meta['seconds'],3),'quant errors',sum(x['peak_mismatch']for x in checks),'mae',np.mean([x['rgb_mae']for x in checks]),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('scenes',nargs='+')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--arm',default='relief')
    p.add_argument('--dest',type=Path,default=None)
    p.add_argument('--appearance',choices=['original','consensus','calibrated'],default='original')
    args=p.parse_args()
    if args.appearance!='original' and args.dest is None:args.dest=SURFACE.parent/f'surface_{args.appearance}'
    parent=SURFACE.parent;parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=parent)as tmp:
        fun=build(tmp)
        for sc in args.scenes:collect(sc,fun,tmp,args.workers,args.arm,args.dest or (SURFACE if args.arm=='relief'else parent/f'surface_{args.arm}'),args.appearance)
