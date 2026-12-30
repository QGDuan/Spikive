"""Recreate the real U20 frontier under train-camera-only prompts."""
from infer import *
import zlib
J=Path(__file__).resolve().parents[1]
L=Path('/dev/shm/gsn22')
CFG=meta(HERE/'metrics/lock')['methods']
def state(st):
    sc,t=st;tag=job(*st);dest=L/f'record/{tag}.npz'
    if dest.exists():return
    h=meta(HERE/f'metrics/fits/{tag}.stim.json')
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        d=Path(tmp);rec=setting(sc,t,dict(U20=CFG['U20']),d,['U20'])
        assert rec['feature']==meta(HERE/f'metrics/proof/{tag}_U20')['model']['feature']
        rec['train']=h['train'];assert len(set(rec['train']))==90
        (d/'meta.json').write_text(json.dumps(rec))
        subprocess.run(['node','--v8-pool-size=1',J/'code/state.cjs',d],check=True)
        n=rec['n'];table=np.memmap(d/'state','<u2',mode='r',shape=(90,n))
        contact=np.fromfile(d/'contact','u1').reshape(90,-1)
        logs=meta(d/'summary')
        assert np.array_equal(np.sum(table>0,axis=1),[a['core']+a['terminal']for a in logs])
        assert np.array_equal(np.unpackbits(contact,axis=1).sum(1),[a['touched']+1 for a in logs])
        ix=np.flatnonzero(table).astype('i4')
        arr=dict(idx=ix,age=table.ravel()[ix],contact=contact,seed=np.array(rec['train'],'i4'))
        details=dict(scene=sc,teacher=t,n=n,feature=rec['feature'],stimulus=h['train'],records=logs,
                     digest={k:sha(v)for k,v in arr.items()})
        (J/f'metrics/fits/{tag}.state.json').write_text(json.dumps(details))
        with dest.with_suffix('.tmp').open('wb')as f:np.savez(f,**arr)
        dest.with_suffix('.tmp').replace(dest)
        print(tag,len(ix),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(6)as pool:
        list(pool.map(state,[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in SCENES]))
