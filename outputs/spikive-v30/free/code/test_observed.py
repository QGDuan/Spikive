"""Runtime parity and mechanistic count audit for the post-seal missing-value fix."""
from test_session import *
from observed_session import Corrected
from observed_hold import CORRECTED,KEY,manifest
import csv
def test():
    assert read(CORRECTED)['sha256']==manifest()
    rt=Corrected()
    log=[];multi=[];rows=[];loads=[]
    invalids=0
    for s in all_scenes:
        b={'scene':s,'mode':'V30'}
        f=rt.process('warm',b)
        assert f['reference']==KEY and rt.process('warm',b)['load_ms']==0
        loads.append(f['load_ms'])
        invalids+=invalid(rt,s,f['n'])
        for group,orig in [('observed','predictions'),('observed-extra','extra')]:
            key=read(U/f'qa/{group}.json')
            if s not in key['sha256']:continue
            path=U/f'{group}/{s}.npz'
            assert hd(path)==key['sha256'][s] and key['freeze']==hd(CORRECTED)
            meta=read(U/f'metrics/{group}/{s}.json')
            assert meta['token']==f['token_sha']and meta['xyz']==f['xyz_sha']and meta['freeze']==key['freeze']
            with np.load(path)as z:obs=z[KEY]
            with np.load(U/f'{orig}/{s}.npz')as z:base=z['V30']
            for entry in meta['events']:
                seed=entry['seed'];q=entry['q'];pts=[(seed,1)]
                for mode in MODES:
                    o=rt.process('click',dict(b,mode=mode,prompts=prompts(pts)))
                    bits=validate(o,pts,mode)
                    assert o['reference']==KEY and o['observed_rivals']==entry['rivals']
                    if mode=='V30':
                        assert np.array_equal(bits,obs[q]) and o['sha']==entry['sha']
                        assert sha(rt.active.one(seed,mode,check=True)['ids'])==o['sha']
                        old=int(np.unpackbits(base[q]).sum())
                        rows.append(dict(group=group,scene=s,q=q,seed=seed,valid=o['observed_rivals'],n=f['n'],
                                         before=old,after=o['fired'],changed=int(np.unpackbits(base[q]^bits).sum())))
                    log.append(dict(scene=s,group=group,q=q,seed=seed,mode=mode,
                        **{k:o[k]for k in ('sha','fired','observed','events','cross','propagate_ms','ms','service_ms')}))
            if group=='observed':
                points=[d['seed']for d in meta['events']]
                for mode in MODES:
                    pts=[(points[0],1),(points[1],0),(points[2],1)]
                    r=rt.process('click',dict(b,mode=mode,prompts=prompts(pts)))
                    a=validate(r,pts,mode)
                    o=rt.process('click',dict(b,mode=mode,prompts=prompts(pts[::-1])))
                    assert np.array_equal(a,validate(o,pts[::-1],mode))
                    multi.append(dict(scene=s,mode=mode,fired=o['fired'],service_ms=o['service_ms'],sha=sha(a)))
        assert sha(rt.active.e.token.cpu().numpy())==f['token_sha']
        print(s,len(log),len(multi),flush=True)
    rt.close()
    assert len(log)==819 and len(multi)==84 and len(rows)==273 and invalids==504
    with (U/'qa/correction.csv').open('w')as w:
        c=csv.DictWriter(w,list(rows[0]));c.writeheader();c.writerows(rows)
    save(U/'qa/session-observed.json',dict(freeze=hd(CORRECTED),tests=log,multi=multi,invalid=invalids,loads=loads,
                                     device=t.cuda.get_device_name(0),peak_reserved_mib=t.cuda.max_memory_reserved()//2**20))
if __name__=='__main__':test()
