from source13 import *
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
def fit(field):
    sc,t=field
    key=sc+'_'+t
    meta=json.loads((ROOT/'ply'/sc/(t+'.json')).read_text())
    lib=ct.CDLL(str(R/'tree'/'partition.so'));func=lib.estimate13
    func.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    with zipfile.ZipFile(V/'models/linked12.zip')as z:
        h=json.loads(z.read('linked/'+key+'.json'))
        W=z.read('linked/'+key+'.aff');c=z.read('linked/'+key+'.idx')
        assert h['feature']==meta['feature_sha']and h['teacher']==t and h['scene']==sc
        assert hashbytes(W)==h['W']and hashbytes(c)==h['idx']
        W=np.frombuffer(W,'u1');c=np.frombuffer(c,'<u2')
    results=[];n=len(c)
    assert n==meta['n']
    for v in ('A','B'):
        tree=np.load(R/f'tree/{key}_{v}.npy')
        assert tree.shape[1]==10 and tree.dtype=='f4'and tree.flags.c_contiguous
        x=np.empty(n,'f4');y=np.empty((4,n),'i4');w=np.empty((4,n),'f4')
        assert func(n,len(tree),*[u.ctypes.data for u in (tree,W,c,x,y,w)])==0
        assert np.isfinite(w).all()and w.min()>=0 and w.max()<=1.0001
        for idx,k in enumerate(['dice','small','ratio','wide']):
            d=R/('part'+v+k);d.mkdir(exist_ok=True,parents=True)
            # Compress densely relabelled assemblies. Only a scalar latent code per neuron.
            _,label=np.unique(y[idx],return_inverse=True)
            a=label.ravel().astype('<i4');a.tofile(d/(key+'.id'))
            np.rint(w[idx]*255).astype('u1').tofile(d/(key+'.q'))
            results.append((v,k,int(label.max()),round(float(np.median(w[idx])),3)))
    print(key,results,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5)as pool:list(pool.map(fit,[(sc,t)for sc in scenes for t in teachers]))
