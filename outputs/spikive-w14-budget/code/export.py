"""One data layout across four variants at the original accepted step count."""
from settings import *
from packet import pack
from receiver import VERSIONS,TAGS,init,flags
def scene(s):
    base=read(raw(s)/'base.json')
    ref=read(C/f'refs/{s}.json')
    # Shared frozen fields are packed separately from address codes and synapses.
    data=read(C/f'input/shared/{s}.json')
    assert base['xyz']==data['xyzSha'] and base['adj']==data['adjSha'] and base['f']==data['featureSha']
    roots={}
    for name,path in [('w14','with-mask'),('clean','init')]:
        root=D/f'spikive-0/{path}/{s}'
        codes=np.fromfile(root/'codes.u16','<u2');W=np.fromfile(root/'W.u8','u1')
        meta=read(root/'meta.json')
        assert sha(codes)==meta['codes'] and sha(W)==meta['W'] and len(codes)==base['n']
        roots[name]=pack(s,dict(codes=codes,W=W))
    assert roots['w14']['sha']!=roots['clean']['sha']
    data.update(graphs=roots,rounds={})
    for r in ROUNDS:
        versions={}
        for v in VERSIONS:
            a=read(C/f'fit/{r}/{s}/{v}.json')
            n=ref['calls']['receiver']['accepted']
            assert a['steps']==n and a['rows']==ref['trainSha'] and a['end']==base['read14']
            w=np.asarray(a['weights'],'<f8')
            initial,g=init(v)
            assert np.array_equal(initial,a['initial']) and np.all(w[~g]==0) and np.isfinite(w).all()
            assert len(w)==48 and np.any(w[5:8])==flags(v)['joint']
            if v=='v0.0':assert w[:5].tolist()==base['weights']
            payload=pack(s,dict(receiver=w,end14=np.array(a['end'],'<f8'),tag=np.array([ROUNDS.index(r),TAGS[v],n],'<u4')))
            versions[v]=payload
        assert len({v['sha'] for v in versions.values()})==len(VERSIONS)
        data['rounds'][r]=versions
    data['steps']=ref['calls']['receiver']['accepted'];data['terminal']=ref['calls']['sphere']['accepted']
    write(C/f'net/{s}.json',data)
    return s,data
if __name__=='__main__':
    assert S.is_dir()
    assert LIVE.resolve()!=S.resolve(), 'Build outside the active service.'
    with ProcessPoolExecutor(4) as pool:bank=dict(pool.map(scene,keys()))
    save(C/'bank.json',bank)
    print(len(bank),sum(len(a['rounds'][r]) for a in bank.values() for r in ROUNDS))
