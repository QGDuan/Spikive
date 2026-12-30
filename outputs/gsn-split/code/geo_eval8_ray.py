"""Exact FHGS transmittance samples at the prompt pixels. No evaluation labels."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile,subprocess,hashlib,os
import numpy as np
from geo_eval8 import SCENES,TMP,SOURCE,TEACHERS,load_geometry,sha,eval6,A,require

STORE=TMP/'geo-witnesses'


def build(path):
    import observations as ob
    import dtu_scene
    # Skip unrelated pixels. Each pixel has its own independent transmittance.
    raw=Path(dtu_scene.__file__).with_name('hits.cpp').read_text()
    require(raw.count('long long capacity) {')==1 and raw.count('if (!T) continue;')==1,'changed ray kernel')
    raw=raw.replace('long long capacity) {','long long capacity, const uint8_t *keep) {')
    raw=raw.replace('if (!T) continue;','if (!keep[pixel] || !T) continue;')
    cpp=path/'sparse.cpp';so=path/'sparse.so'
    cpp.write_text(raw)
    subprocess.run(['g++','-O3','-fPIC','-std=c++17','-shared',str(cpp),'-o',str(so)],check=True)
    base=ob.build(path)
    f=ct.CDLL(str(so)).render
    f.restype=base.restype
    f.argtypes=list(base.argtypes)+[ct.c_void_p]
    return f


def compute(fun,sc,arm,views,opacity,qs,n):
    import observations as ob
    from scipy.spatial.transform import Rotation
    geom=load_geometry(sc,arm,n)
    axes=Rotation.from_quat(geom['quat'][:,[1,2,3,0]]).as_matrix()[:,:,:2]*np.exp(geom['scale'].astype(float))[:,None,:]
    scene=geom['xyz'],axes,opacity
    shots=[None]*len(qs);top=np.empty(len(qs),'i4')
    for v in sorted(set(q['src']for q in qs)):
        cam=views[v];w,h=cam[1:3]
        keep=np.zeros((h,w),'u1')
        subset=[(i,q)for i,q in enumerate(qs)if q['src']==v]
        for i,q in subset:keep[q['y'],q['x']]=1
        def sparse(*args):return fun(*args,keep.ctypes.data)
        ids,_,hits=ob.render(sparse,scene,cam,1,True)
        for i,q in subset:
            x,y=q['x'],q['y'];pix=y*w+x
            start,end=np.searchsorted(hits['pix'],[pix,pix+1])
            shots[i]=hits[start:end].copy()
            top[i]=ids[y,x]
            if end>start:require(shots[i]['id'][np.argmax(shots[i]['w'])]==top[i],'changed winner')
            else:require(top[i]==-1,'missing winner')
    flat=np.concatenate(shots)
    out=STORE/arm/f'{sc}.npz';out.parent.mkdir(exist_ok=True,parents=True)
    with out.with_suffix('.part').open('wb')as f:
        np.savez(f,offset=np.r_[0,np.cumsum([len(x)for x in shots])],hits=flat,top=top,
                 geom=A.digest(SOURCE/f'{arm}/{sc}.npz'),hits_sha=sha(flat))
    out.with_suffix('.part').replace(out)
    return len(flat)


def prepare():
    from scipy.special import expit
    from dtu_scene import config,inputs
    from plyfile import PlyData
    with tempfile.TemporaryDirectory(dir=TMP)as temp:
        path=Path(temp)
        fun=build(path)
        for sc in SCENES:
            qs=eval6.tasks(sc)
            meta=eval6._prepare(sc,path,qs)
            c=config(path/'config.json')
            _,f,vs=inputs(c)
            views={int(Path(x[0]).stem):x for x in vs}
            a=PlyData.read(str(c['workspace']/c['model']))['vertex'].data
            op=expit(a['opacity'].astype(float))
            require(len(a)==meta['n']and sha(f)==meta['feature_sha256'],'archive changed')
            with ThreadPoolExecutor(max_workers=3)as pool:
                n=list(pool.map(lambda arm:compute(fun,sc,arm,views,op,qs,len(a)),('rgb',*TEACHERS)))
            print(sc,len(qs),n,flush=True)


if __name__=='__main__':prepare()


def policies(sc,arm,f,winners):
    """Old V6 support and a same-ray, contribution-weighted membership consensus."""
    import ray6
    from types import SimpleNamespace
    with np.load(STORE/arm/f'{sc}.npz',allow_pickle=False)as a:
        require(a['geom'].item()==A.digest(SOURCE/f'{arm}/{sc}.npz'),'ray geometry mismatch')
        require(np.array_equal(winners,a['top']),'sparse and dense ray winners differ')
        h=a['hits'];offset=a['offset']
        require(sha(h)==a['hits_sha'].item()and len(offset)==len(winners)+1,'hit checksum mismatch')
    out={m:winners.copy()for m in ('support','consensus')}
    for i,s in enumerate(winners):
        sample=h[offset[i]:offset[i+1]].copy()
        if not len(sample):continue
        ids=sample['id'];w=sample['w'].astype('f8')
        # The ray6 routine sees an isolated pixel; only the flattened position
        # becomes 0. The full list and front-to-back order are unchanged.
        sample['pix']=0
        one=SimpleNamespace(render=lambda *_:(np.asarray([[s]]),None,sample))
        row=dict(x=0,y=0)
        ray6.pick(SimpleNamespace(f=f),one,None,None,None,[row])
        out['support'][i]=row['seed']
        votes=np.zeros(len(w));agreement=np.zeros(len(w))
        for v in range(f.k):
            label=f.winner[v,ids];conf=f.c[v,ids].astype('f8')
            reliability=conf*f.quality[f.offset[v]+label]*(label>0)
            votes+=reliability
            # Same-camera posterior mass voting for this candidate's label.
            # Re-normalization by total visible mass of this camera's ray
            # makes every observing camera one vote, including near misses.
            weight=conf*w
            if weight.sum()>0:
                _,inv=np.unique(label,return_inverse=True)
                pooled=np.bincount(inv,weights=weight)[inv]/weight.sum()
                agreement+=reliability*pooled
        vote=w*votes
        require((ids[vote.argmax()]if vote.max()>0 else s)==row['seed'],'V6 prior mismatch')
        combined=w*agreement
        if combined.max()>0:out['consensus'][i]=ids[combined.argmax()]
    return out
