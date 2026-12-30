"""A single native trajectory per click. Arrays are handed to the rendering team."""
from sweep import *
import inspect
from run import execute as previous_execute
# Preserve all the baseline checks, substituting only the new field factory.
text=inspect.getsource(previous_execute)
assert text.count("N/'code/field19.cjs'")==1
exec(text.replace("N/'code/field19.cjs'","HERE/'code/field20.cjs'"))
BASE=OLD['U19']
def setting(s,t,methods,d,contacts=None):
    # New parameters live exclusively in this group's model. The old code
    # resolves all geometry and pretrained inputs, including bias17 and soma.
    base={k:(BASE if '+pulse' in v or v.endswith('+soft') else v) for k,v in methods.items()}
    rec=build(s,t,base,d,contacts)
    path=HERE/f'models/{job(s,t)}.json'
    store=json.loads(path.read_bytes())
    assert (store['teacher'],store['scene'])==(t,s)
    used={next(x for x in v.split('+') if x.startswith('wb'))for v in methods.values() if '+pulse' in v}
    rec.update(methods=methods,pulse20={k:store['params'][k]for k in used},model20=sha(path.read_bytes()))
    route_keys=[x for v in methods.values() for x in v.split('+') if x.startswith('axW')]
    if route_keys:
        from edge import route
        codes=np.fromfile(d/'groupspread.codes','<u2')
        orig=np.fromfile(d/'groupspread.W','u1').reshape(K,K)
        for x in set(route_keys):
            w=route(orig,codes,rec['pulse20']['wb'+x[3:]])
            rec['extra'][x]=sha(w)
            rec.setdefault('routeChanges',{})[x]=dict(up=int((w>orig).sum()),down=int((w<orig).sum()),
                                  add=int(((w>127)&(orig<128)).sum()),remove=int(((w<128)&(orig>127)).sum()))
            w.tofile(d/x)
    return rec
def run_group(item,methods,blind=False):
    s,t=item;tag=job(s,t)
    seed=E/f'dev/in/{tag}_U16.json'
    dev=json.loads(seed.read_bytes());warm=dev['rows'][:4] if blind else []
    touch=['U18','U19','U20'] if blind else []
    if blind:
        seed=HERE/'objects/seed20.csv'
        get=[r for r in read(seed)if (r['teacher'],r['scene'],r['geometry'])==(t,s,'U16')]
        get.sort(key=lambda x:int(x['q']))
        assert get and [int(r['q'])for r in get]==list(range(len(get)))
        rows=[{k:int(r[k])for k in ('seed','x','y','src')}for r in get]
        root=F/'eval/blind/out'
    else:
        rows=dev['rows']
        root=E/'dev/out'
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=F/'tmp')as tmp:
        d=Path(tmp);rec=setting(s,t,methods,d,touch)
        assert dev['ply_sha']==rec['ply'] and dev['n']==rec['total']
        for label,arr,summary in execute(d,rec,rows,warm):
            dst=root/f'{tag}_{label}.npz'
            if not blind and label in ('U18','U19'):
                if label=='U18':
                    assert sha(arr['ids'])==meta(Z/f'metrics/proof/{tag}_{label}')['ids_sha']
            if label in touch:
                f=F/f'eval/contacts/{tag}_{label}.npy';f.parent.mkdir(exist_ok=True,parents=True)
                bits=np.fromfile(d/(label+'.touch'),'u1').reshape(len(rows),-1)
                assert bits.shape[1]==(rec['n']+7)//8
                assert np.array_equal(np.unpackbits(bits,axis=1).sum(1),arr['touched']+(arr['seeds']>=0))
                with f.with_suffix('.tmp').open('wb')as w:np.save(w,bits)
                f.with_suffix('.tmp').replace(f)
            with dst.with_suffix('.part').open('wb')as f:np.savez(f,**arr)
            if blind:
                details=dict(sha=sha(dst.with_suffix('.part').read_bytes()),ids_sha=sha(arr['ids']),input=sha(seed.read_bytes()),
                             model={k:v for k,v in rec.items() if k!='pulse20'},trace=summary)
                path=HERE/f'metrics/proof/{tag}_{label}.json'
                if path.exists():
                    orig=json.loads(path.read_bytes())
                    assert all(orig[k]==details[k] for k in ['ids_sha','input','model'])
                    assert orig['sha']==details['sha']
                else:
                    with path.open('x')as h:json.dump(details,h)
            dst.with_suffix('.part').replace(dst)
    print(tag,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--blind',action='store_true')
    p.add_argument('arms',nargs='*');p.add_argument('--jobs',type=int,default=6)
    opt=p.parse_args()
    if opt.blind:
        assert not opt.arms
        from seal import check
        methods=check()['methods']
    else:
        methods={k:v.replace('@',BASE)for k,v in (arg.split('=')for arg in opt.arms)}
    with ThreadPoolExecutor(opt.jobs)as workers:
        list(workers.map(lambda p:run_group(p,methods,opt.blind),[(s,t)for s in SCENES for t in FIELDS]))

