"""Same training rows, task, sensor and event evidence as time12. No decoder outputs."""
from budget import *
def prepare(s):
    ref=read(C/f'refs/{s}.json')
    assert ref['clockError']==ref['terminalError']==0
    path=J/f'tasks/{s}.npz'
    assert h(path)==ref['file']
    with np.load(path,allow_pickle=False) as z:
        keep=z['k']!=0
        x,m,y,q,a,strength,sim,lag,live=[z[k][keep] for k in ['X','M','y','q','a','strength','sim','lag','live']]
        assert t.digest(q)==ref['trainSha'] and len(q)==ref['train']
    k=D/('gsn-v35/fit' if s.startswith('d_') else 'gsn-v34/full14')
    folder=k if s.startswith('d_') else W
    info=read(folder/f'ply/{s}/sam2.json')
    data=np.memmap(folder/f'ply/{s}/sam2.ply',dtype='<f4',mode='r',offset=info['header'],shape=(ref['n'],110))
    assert t.digest(data[:,61:93])==ref['input']
    f=t.unit(data[:,61:93].copy())
    adj=np.fromfile(k/f'eval/{s}.adj','<u4').reshape(len(f),12)
    assert t.digest(adj)==ref['adj']
    # Frozen SAM2 keys and values with normalized query. Query addresses its 12 neighbors plus itself.
    block=f[np.column_stack([a,adj[a]])]
    logits=(block*f[a,None,:]).sum(2)
    attention=np.exp(logits-logits.max(1,keepdims=True))
    updated=(block*attention[:,:,None]).sum(1)/attention.sum(1,keepdims=True)-f[a]
    residual=(updated*f[q]).sum(1)
    assert np.allclose((f[q]*f[a]).sum(1),x[:,2],atol=1e-6)
    i,j=np.nonzero(live);age=lag[i,j]
    e=(strength[i,j]*sim[i,j]).astype('f8')
    m2=np.zeros_like(m);np.add.at(m2,(i,age),e)
    assert np.array_equal(m,m2)
    o=dict(x=x,m=m,y=y,q=q,a=a,context=residual,i=i,age=age,e=e,sh=strength[i,j],sim=sim[i,j])
    pt=J/f'physical/{s}.npz';pt.parent.mkdir(exist_ok=True,parents=True)
    np.savez(pt,**o)
    write(C/f'input/{s}.json',dict(scene=s,rows=len(q),events=len(i),sha=h(pt),rowsSha=t.digest(q),teacher=t.digest(y),context=t.digest(residual),mass=t.digest(m2)))
    print(s,len(q),len(i),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(prepare,keys()))
