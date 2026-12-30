"""One world-space trajectory, no target-view information at inference."""
from state22 import *
import inspect
from run import execute as previous_execute
exec(inspect.getsource(previous_execute).replace("N/'code/field19.cjs'","J/'code/field22.cjs'"))
PREV=J.parent/'gsn-v21'
PRIOR=meta(PREV/'metrics/lock')['methods']
def method(key):
    if key in ['U20','U21']:return PRIOR[key]
    return CFG['U20']+'+signed22+'+key.replace('_','+')
def setup22(s,t,methods,d):
    tag=job(s,t);rec=setting(s,t,methods,d,list(methods))
    p=J.parent/f'gsn-v22/models/{tag}.json';fit=meta(p)
    use21=any('+relay21+' in v for v in methods.values())
    prev=PREV/f'models/{tag}.json'
    if use21:old=meta(prev)
    else:old={k:fit[k] for k in ('scene','teacher','feature','support_sha')}
    assert (fit['scene'],fit['teacher'],fit['feature'])==(s,t,rec['feature'])==(old['scene'],old['teacher'],old['feature'])
    # Only the unchanged U21 arm uses this support. U22 does not read this channel.
    if use21:
      with np.load(J.parent/f'gsn-v22/models/{tag}.responses.npz')as pack:
        raw=pack['support'];assert sha(raw)==fit['support_sha']==old['support_sha']
        raw.tofile(d/'support21')
      old['fits']={'RadialHarmonic':old['fits']['RadialHarmonic']}
    names={v.split('+signed22+')[1].split('+')[0] for v in methods.values()if '+signed22+' in v}
    fit['fits']={k:fit['fits'][k]for k in sorted(names)}
    for k,entry in fit['fits'].items():
        entry['agreement']='Independent' in k
    rec.update(model21=sha(prev.read_bytes()) if use21 else None,fit21=old,model22=sha(p.read_bytes()),fit22=fit)
    return rec
def check_train(tag,rec,arm,d):
    from fit22 import augment
    model=rec['fit22']['fits'][arm.split('+signed22+')[1].split('+')[0]]
    with np.load(L/f'fit/{tag}.npz')as data:
        x,h,ax,hx,p,mass=augment(tag,data)
        b=np.array(model['params'])
        v=x[0]@b[:26]
        a=mass*x[0,:,16]
        sign=2/(1+np.exp(-v))-1
        def emit(s):return (s@p)/(1+s.sum())
        pos=emit(sign.clip(0)*(mass-a));neg=emit((-sign).clip(0)*a)
        z=v+b[39]*pos+b[40]*neg
        ref=np.column_stack((x[0],pos,neg,z))
        ref[:,[9,10,18]]=0
        dump=np.fromfile(d/'x22','<f8').reshape(K,-1)
        cols=np.unique(data['code'])
        dop=np.abs(ref[cols]-dump[cols]).max(0)
        raw=np.memmap(d/'h22','<f8',mode='r').reshape(-1,14)[data['rows'][0]]
        v=np.column_stack((h[0],z[data['code']]+h[0]@b[26:39]))
        keep=np.isfinite(raw[:,0])
        dev=np.abs(raw[keep]-v[keep]).max(0,initial=0)
        assert max(dop.max(),dev.max())<.001,(tag,dop,dev)
        print(tag,len(cols),keep.sum(),float(dop.max()),float(dev.max()),flush=True)
def cohort(split):return J/'objects'/dict(blind='',extra='extra',input_gap='extra/input_gap')[split]
def run(st,methods,split):
    s,t=st;tag=job(*st)
    check=split=='check';blind=split in ('blind','extra','input_gap')
    src=J if blind else PREV if split=='prior' else HERE if split=='primary' else HERE/'large'
    seed=cohort(split)/'seed22.csv' if blind else src/('objects/seed21.csv' if split=='prior' else 'objects/seed20.csv')
    get=[r for r in read(seed)if (r['teacher'],r['scene'],r['geometry'])==(t,s,'U16')]
    get.sort(key=lambda x:int(x['q']))
    assert get and [int(r['q'])for r in get]==list(range(len(get)))
    rows=[{k:int(r[k]) for k in ('seed','x','y','src')}for r in get]
    target=L/'eval'/('' if split=='blind'else split) if blind else L/split
    root=target/'blind/out' if blind else target/'out'
    root.mkdir(exist_ok=True,parents=True);(target/'contacts').mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=L/'tmp')as tmp:
        d=Path(tmp);rec=setup22(s,t,methods,d)
        train=meta(J/f'metrics/fits/{tag}.state.json')['stimulus']
        if check:
            rows=[dict(seed=train[0])];rec['dump22']=True
        assert rec['ply']==meta(HERE/f'metrics/proof/{tag}_U20')['model']['ply']
        warm=[dict(seed=x)for x in train[:3]] if blind else []
        if blind:assert not set(train)&{int(r['parent']) for r in get}
        for label,arr,summary in execute(d,rec,rows,warm):
            if check:
                check_train(tag,rec,methods[label],d)
                continue
            if not blind and label in ('U20','U21')and (label=='U20'or split=='prior'):
                assert sha(arr['ids'])==meta(src/f'metrics/proof/{tag}_{label}')['ids_sha']
            dst=root/f'{tag}_{label}.npz'
            bits=np.fromfile(d/(label+'.touch'),'u1').reshape(len(rows),-1)
            assert bits.shape[1]==(rec['n']+7)//8
            assert np.array_equal(np.unpackbits(bits,axis=1).sum(1),arr['touched']+(arr['seeds']>=0))
            def save(name,data):
                f=target/f'{name}/{tag}_{label}.npy'
                f.parent.mkdir(exist_ok=True,parents=True)
                with f.with_suffix('.tmp').open('wb')as w:np.save(w,data)
                f.with_suffix('.tmp').replace(f)
            save('contacts',bits)
            with dst.with_suffix('.part').open('wb')as w:np.savez(w,**arr)
            details=dict(sha=sha(dst.with_suffix('.part').read_bytes()),ids_sha=sha(arr['ids']),input=sha(seed.read_bytes()),
                         model={k:v for k,v in rec.items() if k not in ('pulse20','fit21','fit22')},trace=summary,contacts_sha=sha(bits))
            if label=='U22':
                union=np.zeros_like(bits)
                for channel in ['relayed','inhibited','revoked']:
                    values=np.fromfile(d/(channel+'.bits'),'u1').reshape(bits.shape)
                    assert not np.any(values&~bits)and not np.any(values&union)
                    union|=values
                    assert np.array_equal(np.unpackbits(values,axis=1).sum(1),[r.get(channel+'22',0)for r in summary['rec']])
                    details[channel+'_sha']=sha(values);save(channel,values)
            path=(J/'metrics'/('' if split=='blind' else split)/'proof' if blind else target/'proof')/f'{tag}_{label}.json'
            path.parent.mkdir(exist_ok=True,parents=True)
            if blind and path.exists():
                orig=meta(path);assert all(orig[k]==details[k]for k in details if k not in ['trace','sha'])
            else:
                path.with_suffix('.tmp').write_text(json.dumps(details))
                path.with_suffix('.tmp').replace(path)
            dst.with_suffix('.part').replace(dst)
    if not check:print(tag,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['legacy','primary','prior','check','blind','extra','input_gap'])
    p.add_argument('arms',nargs='*');p.add_argument('--jobs',type=int,default=6);p.add_argument('--tag')
    opt=p.parse_args()
    cases=SCENES
    if opt.split in ('blind','extra','input_gap'):
        assert not opt.arms and not opt.tag
        from lock22 import validate
        methods=validate()['methods']
        cases=sorted(set(r['scene']for r in read(cohort(opt.split)/'seed22.csv')))
    else:
        methods={x.split('=')[0]:method(x.split('=')[-1])for x in (opt.arms or ['GeoPair'])}
    def process(st):
        if opt.split not in ['blind','prior','extra','input_gap']:
            f=J/f'models/{job(*st)}.json'
            while not f.exists() or not all(v.split('+signed22+')[1].split('+')[0] in meta(f)['fits'] for v in methods.values()if '+signed22+' in v):time.sleep(1)
        run(st,methods,opt.split)
    with ThreadPoolExecutor(opt.jobs)as pool:
        list(pool.map(process,[(s,t)for t in ['sam1','radio','sam2','dinov3'] for s in cases if not opt.tag or job(s,t)==opt.tag]))
