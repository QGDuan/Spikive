"""Restore actual photo-pane maps separately from weighted alpha masks.
This models the settled overlay, not arbitrary orbital camera or drag preview."""
import hashlib, json,zlib
import numpy as np
def decoded(ray,m,k):
    b=b''.join((ray/'data10'/p).read_bytes() for p in m['parts'])
    assert len(b)==m['packed'] and hashlib.sha256(b).hexdigest()==m['sha']
    x=zlib.decompress(b);assert len(x)==m['raw']
    def take(key):
        off,d,n,tr=m['map'][key];size=np.dtype(d).itemsize
        a=np.frombuffer(x,'u1',n*size,off)
        return (a.reshape(size,n).T.copy()if tr else a).view(d).ravel()
    if k in m['map']:return take(k)
    return take(k+'Run'),take(k+'Val')
def picks(sc,view,method,path,folder,V):
    if method in ('web','check','pulse_gate','relay','guarded'):
        p=folder if method=='guarded' else path
        a=p/f'obs/pick{view}.npz'
        if not a.exists():a=p/f'pick{view}.npz'
        with np.load(a)as arr:return arr['ids']
    t=method.split('_')[-1]
    ray=V/'ray'
    boot=json.loads((ray/'boot12.js').read_text().split('window.BOOT=')[1].split(';')[0])
    info=boot['packs']
    c=next(c for c in boot['catalog'][sc]if str(c['view'])==view)
    b=decoded(ray,info[sc+'-geo'],'pick'+view).copy()
    runs,values=decoded(ray,info[sc+'-'+t+'-pose'],'pick'+view)
    b[runs.cumsum(dtype='i8')-1]=values
    return b.reshape(c['size'][::-1])
