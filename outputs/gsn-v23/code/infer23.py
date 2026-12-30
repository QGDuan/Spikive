"""Offline locked arms. All decisions finish before projection to any other camera."""
from fit23 import *
exec(inspect.getsource(previous_execute).replace("N/'code/field19.cjs'","J/'code/field23.cjs'"))
def run23(st,methods,mode):
    s,t=st;tag=job(s,t);blind=mode in ['blind','extra','gap','confirm']
    while not (J/f'models/{tag}.json').exists():time.sleep(.5)
    seed=((J/'objects'/('' if mode=='blind'else mode)) if blind else PRIOR22/'objects')/'seed22.csv'
    get=[r for r in read(seed)if (r['teacher'],r['scene'],r['geometry'])==(t,s,'U16')]
    if not get and blind and mode!='blind':return
    get.sort(key=lambda x:int(x['q']))
    assert get and [int(r['q'])for r in get]==list(range(len(get)))
    rows=[{k:int(r[k]) for k in ('seed','x','y','src')}for r in get]
    target=L/'eval'/('' if mode=='blind'else mode) if blind else L/mode
    root=target/'blind/out' if blind else target/'out'
    proof=J/'metrics'/('' if mode=='blind'else mode)/'proof' if blind else J/'dev'/mode/'proof'
    for f in [root,target/'contacts',proof]:f.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        d=Path(tmp);rec=configure(s,t,methods,d)
        train=meta(J/f'metrics/fits/{tag}.state.json')['stimulus']
        assert rec['ply']==meta(PRIOR22/f'metrics/proof/{tag}_U22')['model']['ply']
        warm=[dict(seed=x)for x in train[:3]] if blind else []
        if blind:assert not set(train)&{int(r['parent']) for r in get}
        for label,arr,summary in execute(d,rec,rows,warm):
            if not blind and label in ('U21','U22'):
                assert sha(arr['ids'])==meta(PRIOR22/f'metrics/proof/{tag}_{label}')['ids_sha']
            dst=root/f'{tag}_{label}.npz'
            bits=np.fromfile(d/(label+'.touch'),'u1').reshape(len(rows),-1)
            assert bits.shape[1]==(rec['n']+7)//8
            assert np.array_equal(np.unpackbits(bits,axis=1).sum(1),arr['touched']+(arr['seeds']>=0))
            with (target/f'contacts/{tag}_{label}.npy').open('wb')as w:np.save(w,bits)
            with dst.with_suffix('.part').open('wb')as w:np.savez(w,**arr)
            details=dict(sha=sha(dst.with_suffix('.part').read_bytes()),ids_sha=sha(arr['ids']),input=sha(seed.read_bytes()),
                         model={k:v for k,v in rec.items() if k not in ('pulse20','fit21','fit22','fit23')},trace=summary,contacts_sha=sha(bits))
            path=proof/f'{tag}_{label}.json'
            if path.exists():
                orig=meta(path);assert all(orig[k]==details[k]for k in details if k not in ['trace','sha'])
                assert all({k:v for k,v in r.items()if 'ms' not in k}=={k:v for k,v in h.items()if 'ms' not in k}for r,h in zip(orig['trace']['rec'],summary['rec'],strict=True))
            else:
                path.with_suffix('.tmp').write_text(json.dumps(details))
                path.with_suffix('.tmp').replace(path)
            dst.with_suffix('.part').replace(dst)
    print(tag,len(rows),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode');parser.add_argument('arms',nargs='*');parser.add_argument('--jobs',type=int,default=5);parser.add_argument('--tag')
    a=parser.parse_args()
    if a.mode in ('blind','extra','gap','confirm'):
        from lock23 import validate
        assert not a.arms and not a.tag
        methods=validate()['methods']
    else:
        assert a.mode.startswith('study')
        methods={v.split('=')[0]:(BASE[v]if '='not in v else method23(v.split('=')[1]))for v in a.arms}
        print(methods)
    with ThreadPoolExecutor(a.jobs)as pool:
        list(pool.map(lambda x:run23(x,methods,a.mode),[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in SCENES if not a.tag or job(s,t)==a.tag]))
