from laws import *
BRANCHES=('logistic','beer','odds','repeat')
def lawname(name):return 'logistic'if name=='repeat'else name
def packlogit(values):
    a=np.ascontiguousarray(torch.cat(values,1).cpu().numpy().astype('<f2'))
    assert a.shape[1]==len(BRANCHES)
    raw=np.ascontiguousarray(a.view('u1').reshape(len(a),len(BRANCHES),2).transpose(1,2,0))
    return zstd.ZstdCompressor(level=3).compress(raw)
def unpacklogit(payload,n):
    raw=zstd.ZstdDecompressor().decompress(payload)
    a=np.frombuffer(raw,'u1').reshape(len(BRANCHES),2,n).transpose(2,0,1).copy().view('<f2')[:,:,0]
    return torch.tensor(a,device='cuda')
def code():
    return {f:sha((A/f).read_bytes())for f in ['laws.py','attenuation17.py']}
def entries():
    p=[A/'models'/(job(s,t)+suffix) for s in SCENES for t in FIELDS for suffix in ['.json','.zst']]
    p.extend(A/'metrics'/(job(s,t)+'_internal.csv')for s in SCENES for t in FIELDS)
    return {str(f.relative_to(A)):sha(f.read_bytes())for f in p}
def fit_one(sc,t,d):
    st=time.monotonic();torch.cuda.reset_peak_memory_stats()
    fit,val,order=groups(d)
    m,info=physical(sc,t);base=m._opacity.detach().clone()
    al0=m.get_opacity.detach().clone()
    assert not d.held and set(info['train'])==set(fit+val)
    rows=[];arrays=[];params={}
    def record(stage):
        for part,views in [('fit',fit),('val',val)]:
            rows.extend(measurements(m,d,sc,t,stage,views,part))
    record('R17')
    for branch in BRANCHES:
        law=lawname(branch)
        raw,trace=fit_opacity(m,d,law,base,order)
        arrays.append(raw)
        z=install(m,base,law,raw)
        delta=m.get_opacity-al0
        params[branch]=dict(loss=trace,abs_alpha=delta.abs().mean().item(),max_alpha=delta.abs().max().item(),avg_alpha=delta.mean().item(),
                            sha=sha(z.cpu().numpy()),max_raw=raw.abs().max().item())
        record(branch)
    assert max(x['loss'][0]for x in params.values())-min(x['loss'][0]for x in params.values())<1e-7
    blob=packlogit(arrays)
    assert torch.equal(unpacklogit(blob,len(base)),torch.cat(arrays,1))
    tag=job(sc,t);dest=A/'models'/tag
    cfg=dict(scene=sc,teacher=t,n=len(base),r17=info['results']['R17']['ply_sha'],feature_sha=info['feature_sha'],
         fit=fit,val=val,order_sha=sha(np.asarray(order,'<i4')),steps=STEPS_ACT,peak=PEAK,
         params=params,sha=sha(blob),bytes=len(blob),seconds=round(time.monotonic()-st,3),snapshot=code(),
         gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20,finished=stamp())
    dump(A/f'metrics/{tag}_internal.csv',rows)
    write(dest.with_suffix('.zst'),blob)
    write(dest.with_suffix('.json'),json.dumps(cfg,indent=1).encode())
    print('done',tag,cfg['seconds'],cfg['gpu_reserved_mib'],[round(params[x]['abs_alpha'],7)for x in BRANCHES],flush=True)

if __name__=='__main__':
    assert not (A/'lock.json').exists()
    lock0=check_lock();signature=code();started=stamp()
    driver=session();dump(A/'metrics/analytic.csv',analytic())
    for sc in SCENES:
        d=load_views(sc)
        for t in FIELDS:
            p=A/'models'/job(sc,t)
            if p.with_suffix('.json').exists():
                assert meta(p)['snapshot']==signature;continue
            fit_one(sc,t,d);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert check_lock()==lock0 and code()==signature
    lock=dict(started=started,finished=stamp(),protocol='Frozen R17. Opacity only, matched initial values and derivatives. Same training split for all laws. Compare all fixed arms without selection. Equal scenes and teachers.',branches=BRANCHES,reference='R17',objective='V16',steps=STEPS_ACT,peak=PEAK,r17_lock_sha=sha((WORK/'lock.json').read_bytes()),code=signature,files=entries())
    write(A/'lock.json',json.dumps(lock,indent=1).encode());print('locked',lock['finished'])
