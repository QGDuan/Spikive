"""Multiview physical adjacency. Render-only camera training rays, no teacher data."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[5]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from self12_train import *
def project(sc):
    tm=time.time()
    lib=ct.CDLL(str(tmp/'tree.so'))
    fn=lib.projgraph;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*4;fn.restype=None
    src=adj/'rays'/f'{sc}.npz'
    with np.load(src)as d:
        xy,peak=d['xy'],d['peak'];v,n=peak.shape
        manifest=json.loads((Path((_sp_data + '/gsn-v26/sam2'))/sc[2:]/'camera.json').read_text())
        assert d['views'].tolist()==manifest['train'] and v==len(set(manifest['train'])) and v in (11,15)
        assert set(manifest['train']).isdisjoint(manifest['held'])
        assert xy.shape==(v,n,2) and xy.dtype==np.uint16 and xy.max()<2000
        assert peak.dtype==np.float32 and peak.flags.c_contiguous and xy.flags.c_contiguous
    k=12;g=np.empty((n,k),'i4');w=np.empty((n,k),'f4')
    fn(n,v,k,xy.ctypes.data,peak.ctypes.data,g.ctypes.data,w.ctypes.data)
    print(sc,float(np.median(w)),time.time()-tm,flush=True)
    np.savez(tmp/(sc+'.npz'),g=g,w=w)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(project,os.environ['SEL_SC'].split()))
