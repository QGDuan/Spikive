"""Compare independent runtime reads to the precommitted decoder outputs for every query and mode."""
from session import Runtime
from hold import t, np, U, STAMP, all_scenes, hd, sha, save, read, hashes, pack, MODES, now
import sys,json

def validate(o,pts,mode):
    pos=[i for i,l in pts if l];neg=[i for i,l in pts if not l]
    ids=np.asarray(o['ids'],dtype='i4')
    assert ids.min()>=0 and ids.max()<o['n'] and len(ids)==o['fired']
    assert o['ids'][:len(pos)]==pos and not set(neg).intersection(o['ids'])
    assert o['same']+o['cross']+len(pos)==len(ids)
    assert o['waves'][0]==len(pos) and o['waves'][-1]==len(ids)
    assert np.all(np.diff(o['waves'])>=0)
    assert sha(ids)==o['sha']
    assert o['release']==30 and o['mode']==mode
    assert o['touched']>=o['fired']
    assert mode!='Instant' or (o['rho']==0 and o['cross']==0)
    syn=o['synapse']
    assert syn['origin']==pos[-1]
    k=syn['total_out']
    assert k==(12 if mode=='Short'else 16)
    assert len(syn['axes'])==len(syn['weights'])==len(syn['strengths'])==len(syn['effective'])==16
    assert not any(syn['weights'][k:]) and not any(syn['effective'][k:])
    axes=np.array(syn['axes'])
    lengths=np.linalg.norm(axes,axis=1)
    assert (np.isclose(lengths,1)|np.isclose(lengths,0)).all()
    kernel=(1+axes@axes.T)**3
    np.testing.assert_allclose((kernel@np.array(syn['strengths'])/kernel.sum(1))[:k],np.asarray(syn['weights'])[:k],atol=1.e-5)
    assert np.all(np.asarray(syn['effective'])<=np.asarray(syn['weights']))
    assert np.isfinite(o['service_ms'])
    return pack(ids,o['n'])
def prompts(pts):return [{'id':a,'label':b}for a,b in pts]
def invalid(rt,scene,n):
    p={'id':1,'label':1};z={'id':0,'label':0};b={'scene':scene,'mode':'V30'}
    tests=[('warm',{}),('warm',{**b,'mask':1}),('click',b),('warm',{**b,'scene':'../x'}),('warm',{**b,'mode':'Old'}),
           ('click',{**b,'prompts':[p],'seed':4}),('unknown',b)]
    tests.extend([('click',dict(b,prompts=a))for a in [[],[p,p],[p,z,z],[z],[{**p,'id':True}],[{**p,'id':-1}],[{**p,'id':n}],[{**p,'label':2}],[{**p,'label':False}],[dict(p,q=1)],33*[p]]])
    for m,x in tests:
        try:rt.process(m,x)
        except ValueError:continue
        raise AssertionError(x)
    return len(tests)
def test():
    assert read(STAMP)['sha256']==hashes()
    rt=Runtime()
    log=[];by_scene=[];multi=[];missing=[]
    for s in all_scenes:
        start=now()
        b={'scene':s,'mode':'V30'}
        a=rt.process('warm',b)
        labels=read(U/f'data/{s}.json')['source']
        assert a['xyz_sha']==labels['xyz'] and a['token_sha']==labels['token']
        assert a['load_ms']>0 and rt.process('warm',b)['load_ms']==0
        errors=invalid(rt,s,a['n'])
        for folder in ('predictions','extra'):
            key=read(U/f'qa/{folder}.json')
            if s not in key['sha256']:continue
            assert key['freeze']==hd(STAMP) and hd(U/f'{folder}/{s}.npz')==key['sha256'][s]
            manifest=read(U/f'metrics/{folder}/{s}.json')
            assert manifest['xyz']==labels['xyz'] and manifest['token']==labels['token']
            assert manifest['freeze']==hd(STAMP) and manifest['seeds']==key['seedsha']
            with np.load(U/f'{folder}/{s}.npz')as packfile:
                arrays={k:packfile[k] for k in MODES}
            for entry in manifest['events']:
                mode=entry['method'];seed=entry['seed'];q=entry['q']
                if mode not in MODES:continue
                pts=[(seed,1)]
                o=rt.process('click',dict(b,mode=mode,prompts=prompts(pts)))
                mask=validate(o,pts,mode)
                assert np.array_equal(mask,arrays[mode][q])
                assert o['sha']==entry['sha'] and o['cross']==entry['cross']
                assert o['load_ms']==0 and o['synapse']['origin']==seed
                if mode=='V30':
                    # Rerun the same decoder with the prior independent unclipped C++ implementation.
                    replay=rt.active.one(seed,mode,check=True)
                    assert sha(replay['ids'])==o['sha']
                log.append(dict(scene=s,group=folder,q=q,seed=seed,mode=mode,
                    **{k:o[k]for k in ('sha','fired','observed','events','cross','propagate_ms','ms','service_ms')}))
            if folder=='predictions':
                points=[e['seed'] for e in manifest['events'] if e['method']=='V30']
                for mode in MODES:
                    pts=[(points[0],1),(points[1],0),(points[2],1)]
                    r=rt.process('click',dict(b,mode=mode,prompts=prompts(pts)))
                    orig=validate(r,pts,mode)
                    pts=pts[::-1]
                    o=rt.process('click',dict(b,mode=mode,prompts=prompts(pts)))
                    assert np.array_equal(orig,validate(o,pts,mode))
                    multi.append(dict(scene=s,mode=mode,fired=o['fired'],service_ms=o['service_ms'],sha=sha(orig)))
        ids=t.where(rt.active.e.f==0)[0]
        if len(ids):
            z=int(ids[0])
            o=rt.process('click',dict(b,prompts=prompts([(z,1)])))
            validate(o,[(z,1)],'V30')
            assert not o['observed']
            missing.append(dict(scene=s,unobserved=len(ids),id=z,fired=o['fired']))
        assert sha(rt.active.e.token.cpu().numpy())==labels['token']
        by_scene.append(dict(scene=s,n=a['n'],invalid=errors,load_ms=a['load_ms'],total_ms=now()-start))
        print(s,len(log),len(multi),len(missing),flush=True)
    rt.close()
    assert len(log)==3*(250+23) and len(multi)==3*28
    save(U/'qa/session.json',dict(freeze=hd(STAMP),scenes=by_scene,tests=log,multi=multi,missing=missing,
                                  device=t.cuda.get_device_name(0),peak_reserved_mib=t.cuda.max_memory_reserved()//2**20))
if __name__=='__main__':test()
