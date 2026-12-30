"""Freeze the input event ledger using 90 training seeds, never a scored image."""
from infer22 import *
PRIOR22=J.parent/'gsn-v22'
BASE=meta(PRIOR22/'metrics/lock')['methods']
def prepare(st):
    s,t=st;tag=job(s,t);dest=L/f'events/{tag}.npz'
    if dest.exists():return
    src=meta(J/f'metrics/fits/{tag}.state.json')
    with tempfile.TemporaryDirectory(dir=L/'tmp') as tmp:
        d=Path(tmp);m=setup22(s,t,{'U22':BASE['U22']},d)
        m['train']=src['stimulus'];assert m['feature']==src['feature']
        (d/'meta.json').write_text(json.dumps(m))
        subprocess.run(['node','--v8-pool-size=1',J/'code/pre.cjs',d],check=True)
        rec=meta(d/'summary');n=m['n'];seed=np.array(m['train'],'i4')
        assert len(rec)==len(set(m['train']))==90
        seen=np.fromfile(d/'contact','u1').reshape(len(rec),-1)
        contact=np.unpackbits(seen,axis=1,count=n)
        assert (contact.sum(1)==[r['contact']for r in rec]).all()
        uid=np.fromfile(d/'before','<i4')
        q=np.repeat(np.arange(len(seed),dtype='i4'),[r['n']for r in rec])
        assert contact[q,uid].all()
        contact[q,uid]=2
        # One row per receiver with a pulse, including suppressed candidates.
        ep,rr=np.nonzero(contact)
        arr=dict(seed=seed,ep=ep.astype('i4'),row=rr.astype('i4'),active=contact[ep,rr]-1,ordered=uid,offset=np.r_[0,np.cumsum([r['n']for r in rec])])
        assert arr['active'].sum()==len(uid)
        audit=dict(scene=s,teacher=t,feature=m['feature'],initial=n,train=src['stimulus'],entries=len(rr),active=len(uid),
                   traces=rec,sha={k:sha(v)for k,v in arr.items()})
        (J/f'metrics/events/{tag}.json').write_text(json.dumps(audit))
        with dest.with_suffix('.tmp').open('wb')as f:np.savez(f,**arr)
        dest.with_suffix('.tmp').replace(dest)
        print(tag,len(rr),len(uid),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(4)as pool:list(pool.map(prepare,[(s,t)for t in ('dinov3','radio','sam1','sam2')for s in SCENES]))
