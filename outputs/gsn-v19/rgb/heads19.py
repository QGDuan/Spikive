"""Same initialization, camera patches and optimizer for all four rendering heads."""
from high19 import *
import io
HEADS={'B19':'base','C19':'direct','R19':'rgb','O19':'ray'}
STEPS=512
MET=ROOT19/'metrics'
def netpath(s,t):
    return ROOT19/'models'/(job(s,t)+'_net')
def head_code():
    return {name:sha((ROOT19/name).read_bytes()) for name in ['heads19.py','high19.py','common19.py','env.sh']}
def head_lock():
    names=head_code()
    for s in SCENES:
        for t in FIELDS:
            p=netpath(s,t)
            for ext in ['.npz','.json']:
                x=p.with_suffix(ext)
                names[str(x.relative_to(ROOT19))]=sha(x.read_bytes())
    return names
def decode_heads(blob):
    models={}
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        for arm in HEADS:
            net=make().eval()
            state={name:torch.from_numpy(z[arm+'/'+name])for name in net.state_dict()}
            net.load_state_dict(state,strict=True)
            net.requires_grad_(False)
            models[arm]=net
    return models
def fit_heads(sc,t,d,code):
    begin=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    m,h,x,y0,r=model19(sc,t)
    assert d.train==r['train'] and not d.held and set(d.train)==set(d.gt)==set(d.cam)
    data=pool(m,d,d.train)
    state={};training={}
    for arm,mode in HEADS.items():
        net,vals=train_net(data,mode,steps=STEPS)
        total=sum(w.numel() for w in net.parameters())
        training[arm]=dict(inputs=mode,parameters=total,steps=STEPS,patches=8*STEPS,first_last_batch=vals)
        for k,w in net.state_dict().items():
            state[arm+'/'+k]=w.cpu().numpy()
    del data
    buf=io.BytesIO();np.savez(buf,**state)
    blob=buf.getvalue()
    nets=decode_heads(blob)
    for arm,net in nets.items():
        for k,v in net.state_dict().items():
            assert np.array_equal(v.cpu().numpy(),state[arm+'/'+k])
    assert digest(h,matrix(x,m))==digest(h,y0)
    obj=dict(scene=sc,teacher=t,n=len(x),base_sha=digest(h,y0),source=r['source'],train=d.train,
        parent_sha=r['parent_sha'],feature_sha=r['feature_sha'],method='local-multiscale-high-pass-v1',heads=training,
        payload_sha=sha(blob),bytes=len(blob),seconds=round(time.monotonic()-begin,3),
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,fit=code,sealed=stamp())
    p=netpath(sc,t)
    write(p.with_suffix('.npz'),blob);write(p.with_suffix('.json'),json.dumps(obj,indent=1).encode())
    print(sc,t,len(x),obj['bytes'],obj['seconds'],obj['peak_reserved_mib'],obj['sealed'],flush=True)
if __name__=='__main__':
    assert not (ROOT19/'lock_heads.json').exists()
    prev.check_lock()
    driver=init19();code=head_code();begin=stamp()
    print('MAIN R19. B19 raw RGB, C19 unconstrained spatial response, O19 additional optical moments.',begin,code,flush=True)
    for s in SCENES:
        d=trace19(s)
        for t in FIELDS:
            p=netpath(s,t)
            if p.with_suffix('.json').exists():
                info=meta(p)
                assert info['fit']==code and info['train']==d.train and info['payload_sha']==sha(p.with_suffix('.npz').read_bytes())
                continue
            fit_heads(s,t,d,code);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
    assert head_code()==code
    lock=dict(start=begin,sealed=stamp(),main='R19',arms=HEADS,base='R18',files=head_lock(),torch=torch.__version__,cuda=torch.version.cuda,
        primary='Multi-scale RGB with a high-pass constraint. Attenuate by accumulated ray opacity. No camera, scene or teacher ID input.',
        protocol='Each head uses 512 identical batches of eight 48x48 crops. Same initialization and optimizer. Same 43 historical held cameras after seal. Macro mean over views, teachers, scenes.')
    write(ROOT19/'lock_heads.json',json.dumps(lock,indent=1).encode())
    print('heads sealed',lock['sealed'])
