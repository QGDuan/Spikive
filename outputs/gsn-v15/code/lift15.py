"""Project only newly born siblings. All 32-dimensional vectors stay outside Adam."""
from data15 import *
import time,subprocess,ctypes as ct,torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit
from scipy.spatial.transform import Rotation
GRIDS=R.parent/'feature/grids32'
def build():
    src=(OUT/'gsn-joint/code/teacher6_surface.cpp').read_text()
    src=src.replace('double* summary) {','double* summary, int32_t* pix) {')
    src=src.replace('peak[last]=std::max(peak[last],e.weight);','if(e.weight>=peak[last]){peak[last]=e.weight;pix[last]=e.pixel;}')
    assert 'pix[last]'in src and 'int32_t* pix)' in src
    source=R/'surface15.cpp';source.write_text(src)
    lib=R/'surface15.so'
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-I',str(OUT/'gsn-interactive/code/frozen'),str(source),'-o',str(lib)],check=True)
    f=ct.CDLL(str(lib)).accumulate6;p=ct.c_void_p
    f.argtypes=[p,p]+[ct.c_int]*4+[ct.c_double]*4+[p]*8
    f.restype=ct.c_longlong
    return f
def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data
def rays(sc,x,fun):
    root,cam,train,held,views,photos=cameras(sc)
    xyz=x[:,:3].copy();n=len(x);axes=Rotation.from_quat(x[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(x[:,55:57].astype(float))[:,None,:]
    opacity=expit(x[:,54].astype(float))
    def one(v):
        name,w,h,K,rot,translation=cam[v]
        with Image.open(root/'images_undistorted'/name)as im:rgb=np.asarray(im.convert('RGB'))
        assert sha(rgb)==photos[v]['sha']
        pixels=np.ascontiguousarray(rgb[1::2,1::2,:])
        pos=xyz@rot.T+translation
        mat=np.ascontiguousarray(np.column_stack([pos,axes[:,:,0]@rot.T,axes[:,:,1]@rot.T,opacity]),dtype='f8')
        order=np.argsort(pos[:,2],kind='stable').astype('i4')
        centre=np.ascontiguousarray(-translation@rot,dtype='f8');stats=np.zeros(4,'f8')
        m,peak,quality=np.zeros((3,n),'f4');pix=np.zeros(n,'<i4')
        num=fun(ptr(mat),ptr(order),n,w,h,2,K[0],K[1],K[2]-.5,K[3]-.5,*map(ptr,(x,centre,pixels,m,peak,quality,stats,pix)))
        assert num>=0
        val=np.sqrt((-np.expm1(-m))*peak.clip(0,1))*quality.clip(0,1)
        iy,ix=np.divmod(pix,pixels.shape[1]);xy=np.stack((2*ix+1,2*iy+1),axis=1).astype('<u2')
        assert (xy<[w,h]).all()
        return xy,peak,np.rint(val*255).astype('u1'),[h,w]
    with ThreadPoolExecutor(3)as pool:xy,peak,surface,size=map(np.stack,zip(*pool.map(one,views)))
    return dict(xy=xy,peak=peak,surface=surface,size=size,views=np.array(views,'<i4'))
def pull(folder,views,xy,peak,surface,size):
    n=peak.shape[1];cache=[];hashes={};total=torch.zeros((n,32))
    for j,v in enumerate(views):
        ids=np.flatnonzero(peak[j]>0)
        x=np.load(folder/f'{v}.npy');assert x.shape[0]==32 and x.dtype==np.float32
        hashes[int(v)]=sha(x)
        grid=torch.from_numpy(x).contiguous()
        uv=(torch.as_tensor(xy[j,ids].astype('f4'))+.5)*2/torch.tensor([int(size[j,1]),int(size[j,0])])-1
        val=F.normalize(F.grid_sample(grid[None],uv[None,None],padding_mode='border',align_corners=False)[0,:,0].T,dim=1)
        weight=torch.as_tensor((surface[j,ids].astype('f4')+.5*peak[j,ids])/255.)
        total[ids]+=weight[:,None]*val
        cache.append((ids,val,weight))
    center=F.normalize(total,dim=1)
    out=torch.zeros_like(total)
    for ids,val,w in cache:
        weight=w*((val*center[ids]).sum(1)-1.).exp()
        out[ids]+=weight[:,None]*val
    a=F.normalize(out,dim=1).numpy()
    assert np.isfinite(a).all()and np.array_equal(np.linalg.norm(a,axis=1)>0,peak.max(0)>0)
    return a,hashes
def do(sc,t,fun):
    tag=job(sc,t);start=time.monotonic()
    src=R/'split'/sc/(t+'.ply');h,x=ply(src);y=x.copy()
    parent=np.load(src.with_suffix('.parent.npy'))
    n0=meta(V/f'ply/{sc}/{t}.ply')['n']
    assert np.array_equal(parent[:n0],np.arange(n0)) and len(np.unique(parent[n0:]))==len(x)-n0
    j=np.r_[parent[n0:],np.arange(n0,len(parent))]
    assert np.array_equal(y[j[:len(j)//2],61:93],y[n0:,61:93])
    d=rays(sc,x,fun)
    tmp=R/'rays'/f'{tag}.writing'
    with tmp.open('wb')as f:np.savez(f,**d)
    tmp.replace(tmp.with_suffix('.npz'))
    sel={k:(a[:,j] if k in ('peak','xy','surface') else a)for k,a in d.items()}
    field,hashes=pull(GRIDS/t/sc,**sel)
    obs=np.any(field!=0,1)
    old=y[j,61:93];overlap=obs&np.any(old!=0,1)
    oldcos=(old[overlap]*field[overlap]).sum(1)
    y[j[obs],61:93]=field[obs]
    ok=np.ones(len(y),bool);ok[j]=False
    assert np.array_equal(y[ok],x[ok])and np.array_equal(x[:,:61],y[:,:61])
    info=dict(scene=sc,teacher=t,n0=n0,n=len(y),siblings=len(j),observed=int(obs.sum()),inherited=int((~obs).sum()),matched=int(overlap.sum()),
              median_cos=float(np.median(oldcos)),mean_cos=float(oldcos.mean()),sha={k:sha(a)for k,a in d.items()},views=d['views'].tolist(),
              inputs=hashes,old=meta(src)['feature_sha'],frozen=sha(y[:,61:93]),seconds=time.monotonic()-start)
    (Z/f'metrics/{tag}_lift.json').write_text(json.dumps(info,indent=1))
    save(R/'ply',sc,t,h,y,parent,dict(source=meta(src)['source'],steps=meta(src)['steps'],arm='U15'))
    print('DONE',tag,info['n'],info['observed'],info['siblings'],round(info['mean_cos'],5),round(info['seconds'],3))
    for suf in ['.ply','.json','.parent.npy']:src.with_suffix(suf).unlink()
if __name__=='__main__':
    torch.set_num_threads(1)
    (R/'rays').mkdir(exist_ok=True)
    fun=build()
    pending=[(s,t)for s in SCENES for t in FIELDS if not (R/f'ply/{s}/{t}.json').is_file()]
    while pending:
        for sc,t in pending.copy():
            if (R/f'split/{sc}/{t}.json').exists() and (GRIDS/t/sc/'READY').exists():
                do(sc,t,fun);pending.remove((sc,t))
        if pending:time.sleep(2)
