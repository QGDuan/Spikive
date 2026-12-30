"""Build RGB-and-feature contours with locally whitened neighboring superpixel differences."""
from g10_common import *
import native8,inspect,cv2
cv2.setNumThreads(1)
def local_embedding(x,adj):
    # Equal weight one robust unit of native feature and observed Lab edge.
    i,j=adj.nonzero()
    samples=np.sum((x[i]-x[j])**2,1)
    scale=np.sqrt(np.median(samples))
    return (x-x.mean(0))/max(scale,1.e-6)
def process(sc,t):
    folder=TMP/f'net/{sc}'
    with np.load(folder/'geo.npz')as z:c=z['c']
    data={'label':np.zeros(c.shape,'<u2')}
    with np.load(TMP/f'rays/{sc}.npz')as z:xy=z['xy']
    for i,v in enumerate(b.plan[sc]['train']):
        parcels,keys,dictionary,quality,(H,W),_=native8.segments(sc,t,v)
        x,y=xy[i].T
        h,w=parcels.shape
        u=((x.astype('f8')+.5)*w/W).astype('i4')
        a=((y.astype('f8')+.5)*h/H).astype('i4')
        table,iv=np.unique(dictionary.view(('V',dictionary.shape[1])).ravel(),return_inverse=True)
        data['label'][i]=np.where(c[i],iv[1+parcels[a,u]],0)
        data[f'dict{i}']=table.view('u1').reshape(-1,dictionary.shape[1])
        data[f'quality{i}']=quality
    save_npz(folder/f'{t}_localedges.npz',**data)
    print(sc,t,'parts generated',flush=True)
def generate(sc,t):
    native8.GSN10_GRID=GRID;native8.local_embedding=local_embedding
    if not getattr(native8,'patched',False):
        code=inspect.getsource(native8.segments).replace("TMP/f'grids/","GSN10_GRID/f'")
        code=code.replace("X=np.column_stack((unit(pooled),.5*unit(color)))","")
        code=code.replace("tree,nc,_,_,_=","X=np.column_stack((local_embedding(pooled,adj),local_embedding(color,adj)))\n    tree,nc,_,_,_=")
        exec(code,native8.__dict__)
        native8.patched=True
    process(sc,t)
    import g10_repeat as rep,g10_compact as comp
    if not getattr(rep,'patched',False):
        for mod,f in [(rep,rep.fit),(comp,comp.go)]:
            source=inspect.getsource(f).replace("{t}.npz","{t}_localedges.npz").replace("t}_repeat","t}_curve").replace("t}_compact","t}_contour").replace("+'_"+"repeat'","+'_curve'").replace("+'_"+"compact'","+'_contour'")
            exec(source,mod.__dict__)
        rep.patched=True
    rep.fit(sc,t)
    comp.go(sc,t,'contour')
if __name__=='__main__':
    for sc in sys.argv[2:]:generate(sc,sys.argv[1])
