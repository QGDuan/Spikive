"""One draw, one trajectory, then share the output with independent reviewers."""
from state import *
import inspect
from run import execute as previous_execute
exec(inspect.getsource(previous_execute).replace("N/'code/field19.cjs'","J/'code/field21.cjs'"))
def method(key):
    if key in ['U19','U20']:return CFG[key]
    return CFG['U20']+'+relay21+'+key.replace('_','+')
def setup21(s,t,methods,d):
    tag=job(s,t);rec=setting(s,t,methods,d,list(methods))
    p=J/f'models/{tag}.json';fit=meta(p)
    assert (fit['scene'],fit['teacher'],fit['feature'])==(s,t,rec['feature'])
    with np.load(J/f'models/{tag}.responses.npz')as pack:
        raw=pack['support'];assert sha(raw)==fit['support_sha']
        raw.tofile(d/'support21')
    names={v.split('+relay21+')[1].split('+')[0] for v in methods.values()if '+relay21+' in v}
    fit['fits']={k:fit['fits'][k]for k in sorted(names)}
    rec.update(model21=sha(p.read_bytes()),fit21=fit)
    return rec
def run(st,methods,split):
    s,t=st;tag=job(*st)
    check=split=='check'
    blind=split=='blind'
    src=J if blind else HERE if split=='primary' else HERE/'large'
    seed=src/('objects/seed21.csv' if blind else 'objects/seed20.csv')
    get=[r for r in read(seed)if (r['teacher'],r['scene'],r['geometry'])==(t,s,'U16')]
    get.sort(key=lambda x:int(x['q']))
    assert get and [int(r['q'])for r in get]==list(range(len(get)))
    rows=[{k:int(r[k]) for k in ('seed','x','y','src')}for r in get]
    target=L/'eval' if blind else L/split
    root=target/'blind/out' if blind else target/'out'
    root.mkdir(exist_ok=True,parents=True);(target/'contacts').mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        d=Path(tmp);rec=setup21(s,t,methods,d)
        train=meta(J/f'metrics/fits/{tag}.state.json')['stimulus']
        if check:
            rows=[dict(seed=train[0])];rec['dump21']=True
        assert rec['ply']==meta(HERE/f'metrics/proof/{tag}_U20')['model']['ply']
        warm=[dict(seed=x)for x in train[:3]] if blind else []
        if blind:
            assert not set(train)&{int(r['parent']) for r in get}
        for label,arr,summary in execute(d,rec,rows,warm):
            if check:
                with np.load(L/f'fit/{tag}.npz')as data:
                    h=np.fromfile(d/'x21','<f4').reshape(K,-1);ids=np.unique(data['code'])
                    truth=data['x'][0,ids]
                    if h.shape[1]==23:
                        with np.load(L/f'fit/{tag}.radial.npz')as r:truth=np.column_stack((truth,r['x'][0,ids]))
                    dif=np.max(abs(h[ids]-truth),0)
                    print(tag,dif.max(),dif.argmax(),flush=True)
                    assert dif.max()<2e-5, (tag,dif)
                continue
            if not blind and label in ('U19','U20'):
                assert sha(arr['ids'])==meta(src/f'metrics/proof/{tag}_{label}')['ids_sha']
            dst=root/f'{tag}_{label}.npz'
            bits=np.fromfile(d/(label+'.touch'),'u1').reshape(len(rows),-1)
            assert bits.shape[1]==(rec['n']+7)//8
            assert np.array_equal(np.unpackbits(bits,axis=1).sum(1),arr['touched']+(arr['seeds']>=0))
            f=target/f'contacts/{tag}_{label}.npy'
            with f.with_suffix('.tmp').open('wb')as w:np.save(w,bits)
            f.with_suffix('.tmp').replace(f)
            with dst.with_suffix('.part').open('wb')as w:np.savez(w,**arr)
            details=dict(sha=sha(dst.with_suffix('.part').read_bytes()),ids_sha=sha(arr['ids']),input=sha(seed.read_bytes()),
                         model={k:v for k,v in rec.items() if k not in ('pulse20','fit21')},trace=summary,contacts_sha=sha(bits))
            path=(J/'metrics/proof' if blind else target/'proof')/f'{tag}_{label}.json'
            path.parent.mkdir(exist_ok=True,parents=True)
            if blind and path.exists():
                orig=meta(path);assert all(orig[k]==details[k]for k in ['ids_sha','contacts_sha','model','input'])
            else:
                path.with_suffix('.tmp').write_text(json.dumps(details))
                path.with_suffix('.tmp').replace(path)
            dst.with_suffix('.part').replace(dst)
    if not check:print(tag,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['legacy','primary','check','blind'])
    p.add_argument('arms',nargs='*');p.add_argument('--jobs',type=int,default=6);p.add_argument('--tag')
    opt=p.parse_args()
    if opt.split=='blind':
        assert not opt.arms and not opt.tag
        from lock21 import validate
        methods=validate()['methods']
    else:
        methods={x.split('=')[0]:method(x.split('=')[-1])for x in (opt.arms or ['Joint'])}
    with ThreadPoolExecutor(opt.jobs)as pool:
        list(pool.map(lambda st:run(st,methods,opt.split),[(s,t)for s in SCENES for t in FIELDS if not opt.tag or job(s,t)==opt.tag]))

