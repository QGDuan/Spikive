"""Verify deployment identities against committed runs. Read no view labels or masks."""
from session import Runtime
from hold31 import *
def validate(r,mode,pts):
    pos=[i for i,y in pts if y]
    assert r['release']==31 and r['reference']=='V31' and r['mode']==mode
    assert r['waves'][0]==len(pos)and r['waves'][-1]==len(r['ids'])==r['fired']
    assert np.all(np.diff(r['waves'])>=0)
    assert r['same']+r['cross']+len(pos)==len(r['ids'])and r['touched']>=r['fired']
    assert r['ids'][:len(pos)]==pos and not set(i for i,y in pts if not y).intersection(r['ids'])
    assert r['sha']==sha(np.asarray(r['ids'],dtype='i4'))
    if mode=='Instant':assert r['rho']==0 and r['cross']==0
    fan=r['synapse'];k=fan['total_out']
    assert fan['origin']==pos[-1]and k==(12 if mode=='Short'else 16)
    axes=np.asarray(fan['axes']);val=np.asarray(fan['strengths'])
    assert axes.shape==(16,3)and len(val)==16
    ker=(1+axes@axes.T)**3
    np.testing.assert_allclose((ker@val/ker.sum(1))[:k],fan['weights'][:k],atol=1.e-5)
    assert not any(fan['weights'][k:])and not any(fan['effective'][k:])
    return pack(np.asarray(r['ids']),r['n'])
def prompt(pts):return [{'id':i,'label':y}for i,y in pts]
def check(group):
    assert read(STAMP)['sha256']==stamp()
    sig=read(U/f'qa/{group}.json')
    assert sig['freeze']==hd(STAMP)
    rt=Runtime()
    tests=[];loads={};multi=[];invalid=0;old=0
    for s,signature in sig['sha256'].items():
        path=U/f'{group}/{s}.npz'
        assert hd(path)==signature
        meta=read(U/f'metrics/{group}/{s}.json')
        b=dict(scene=s,mode='V31')
        warm=rt.process('warm',b)
        assert warm['token_sha']==meta['token']and warm['xyz_sha']==meta['xyz']
        assert warm['reference']=='V31'and warm['release']==31
        loads[s]=warm['load_ms']
        with np.load(path)as z:arrays={k:z[k]for k in MODES}
        seeds=[]
        for row in meta['events']:
            k=row['method']
            if k not in MODES:continue
            seed=row['seed']
            if k=='V31':seeds.append(seed)
            pts=[(seed,1)]
            r=rt.process('click',dict(b,mode=k,prompts=prompt(pts)))
            assert r['load_ms']==0 and r['sha']==row['sha']and r['cross']==row['cross']
            assert np.array_equal(arrays[k][row['q']],validate(r,k,pts))
            tests.append(dict(scene=s,mode=k,seed=seed,**{key:r[key]for key in ('sha','service_ms','ms','propagate_ms','cross','fired','touched','events')}))
        if len(set(seeds))>=3:
            ids=list(dict.fromkeys(seeds))
            for k in MODES:
                pts=[(ids[0],1),(ids[1],0),(ids[2],1)]
                bits=[]
                for p in (pts,pts[::-1]):
                    r=rt.process('click',dict(b,mode=k,prompts=prompt(p)))
                    bits.append(validate(r,k,p))
                assert np.array_equal(*bits)
                multi.append(dict(scene=s,mode=k,sha=sha(bits[0]),ms=r['service_ms']))
        for pts in ([],[(1,1),(1,0)],[(1,0)],[(1,False)],[(warm['n'],1)],[(True,1)],[(1,2)],[(1,1)]*33):
            try:rt.process('click',dict(b,prompts=prompt(pts)))
            except ValueError:invalid+=1
            else:raise RuntimeError('invalid request accepted')
        assert sha(cpu(rt.active.e.token))==meta['token']
        assert not rt.active.e.token.requires_grad
        assert t.cuda.max_memory_reserved()/2**20<3950
        print('verified',s,len(tests),invalid,flush=True)
    rt.close()
    assert len(tests)==3*sig['count']
    save(U/f'qa/session-{group}.json',dict(freeze=hd(STAMP),group=group,tests=tests,ms=loads,invalid=invalid,multi=multi,
                        device=t.cuda.get_device_name(0),peak_MiB=t.cuda.max_memory_reserved()//2**20))
if __name__=='__main__':check(sys.argv[1])
