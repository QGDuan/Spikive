"""Static synapse parameters from training responses; never ships the 3D activation sequences."""
from pack11 import *
D=Path(os.getenv('ACT11','/dev/shm/gsn11/root/history'))
U=Path('/dev/shm/gsn11/root')
fields=Z/'models/weights'
fields.mkdir(exist_ok=True)
def make(sc):
    key=sc+'-geo'
    g=packs[key]
    raw=read(g);n=g['n']
    out=Pack()
    for k in g['map']:
        if k=='adj' or k.startswith('pick'):out.add(k,unpack(raw,g,k))
    path=D/(sc+'_sam1')
    k=2048
    ix=np.fromfile(path.with_suffix('.idx'),'<u2')
    sparse=np.fromfile(path.with_suffix('.inv'),'u1').reshape(k,k)
    a=np.fromfile(path.with_suffix('.seeds'),'<u4')
    v=np.fromfile(path.with_suffix('.rates'),'u1').reshape(len(a),k)
    assert np.array_equal(sparse,sparse.T)
    assert ix.max()<k and len(ix)==n and a.max()<n and len(a)==8192 and len(a)==len(set(a))
    # Lossless, exploit symmetry.
    out.add('basis',ix)
    out.add('probes',a)
    out.add('hebb',sparse[np.tril_indices(k)])
    out.add('spikes',v)
    total=out.save(n,fields,key,level=8)
    m=json.loads((fields/(key+'.json')).read_text())
    print(sc,total,total-json.loads((Z/'models/base11.json').read_text())[key]['packed'],flush=True)
    return m
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5)as pool:rows=list(pool.map(make,SCENES))
    print('growth',sum(m['packed']-json.loads((Z/'models/base11.json').read_text())[sc+'-geo']['packed']for m,sc in zip(rows,SCENES)))
