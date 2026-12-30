"""Multiview physical adjacency. Render-only camera training rays, no teacher data."""
from self12_train import *
def project(sc):
    tm=time.time()
    lib=ct.CDLL(str(tmp/'tree.so'))
    fn=lib.projgraph;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*4;fn.restype=None
    src=adj/'rays'/f'{sc}.npz'
    with np.load(src)as d:
        xy,peak=d['xy'],d['peak'];v,n=peak.shape
        manifest=json.loads((root.parent/'gsn-features/plan.json').read_text())[sc]
        assert d['views'].tolist()==manifest['train'] and v==len(set(manifest['train']))==15
        assert set(manifest['train']).isdisjoint(manifest['test'])
        assert xy.shape==(v,n,2) and xy.dtype==np.uint16 and xy.max()<2000
        assert peak.dtype==np.float32 and peak.flags.c_contiguous and xy.flags.c_contiguous
    k=12;g=np.empty((n,k),'i4');w=np.empty((n,k),'f4')
    fn(n,v,k,xy.ctypes.data,peak.ctypes.data,g.ctypes.data,w.ctypes.data)
    print(sc,float(np.median(w)),time.time()-tm,flush=True)
    np.savez(tmp/(sc+'.npz'),g=g,w=w)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(project,'horse garden room truck lounge bonsai scan97 scan24'.split()))
