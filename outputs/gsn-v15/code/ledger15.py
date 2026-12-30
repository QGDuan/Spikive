"""Archive exact activation sequences, pulse endpoints and dormant recipients."""
from data15 import *
import gzip
def ledger(sc,t,v,pack):
    tag=f'{sc}_{t}_{v}';p=Z/f'archive/trace/{tag}.npz'
    if pack:
        src=R/f'trace/{tag}.npz'
        p.parent.mkdir(parents=True,exist_ok=True)
        with np.load(src)as z:
            if not p.exists():
                with p.with_suffix('.part').open('wb')as f:np.savez_compressed(f,**dict(z))
                p.with_suffix('.part').replace(p)
            with np.load(p)as check:assert set(check)==set(z)and all(np.array_equal(z[k],check[k])for k in z)
    with np.load(p)as z:
        a=dict(z)
    assert sha(a['ids'])==str(a['hash'])==json.loads((Z/f'pulse/checks/{tag}.json').read_text())['variants']['']['ids']
    with gzip.open(Z/f'history/views/{tag}.csv.gz','rt',encoding='utf-8-sig')as f:
        queries={int(r['q']):r for r in csv.DictReader(f) if r['method']==v and r['source']=='True'}
    assert len(queries)==len(a['seeds'])
    for i,r in queries.items():
        j,k=a['offsets'][i:i+2];ids=a['ids'][j:k]
        assert len(ids)==int(r['n']) and sha(ids)==r['id_sha']and a['seeds'][i]==int(r['seed'])
        for key in ['ends','stop','wait']:
            j,k=a[key+'_off'][i:i+2]
            assert k-j==int(r['waves' if key=='ends'else key])
        assert 1+a['same'][i]+a['cross'][i]+a['terminal'][i]==len(ids) if len(ids)else a['seeds'][i]==-1
    return dict(scene=sc,teacher=t,version=v,calls=len(queries),activated=len(a['ids']),ends=len(a['ends']),veto=len(a['stop']),waiting=len(a['wait']),
                id_sha=sha(a['ids']),path=p.name,sha256=sha(p.read_bytes()),size=p.stat().st_size)
if __name__=='__main__':
    rows=[ledger(sc,t,v,'--pack'in sys.argv)for sc in SCENES for t in FIELDS for v in ['U14','U15']]
    out=Z/'archive/trace/index.csv'
    if '--pack' in sys.argv:dump(out,rows)
    else:assert read(out)==[{k:str(v) for k,v in r.items()}for r in rows]
    print('verified',len(rows),{k:sum(z[k]for z in rows)for k in ['calls','activated','ends','veto','waiting','size']})
