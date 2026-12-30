"""Post-hoc packaging only. Check every emitted sequence against the already recorded deployed protocol hash."""
from observed_hold import *
from observed_session import Corrected
EXTRA_FREEZE=U/'qa/freeze-observed-modes.json'
GROUPS={'observed-modes':'observed','observed-modes-extra':'observed-extra'}
NAMES={'InstantObserved':'Instant','ShortObserved':'Short'}
def seal():
    assert not EXTRA_FREEZE.exists() and read(CORRECTED)['sha256']==manifest()
    paths=[CORRECTED,U/'qa/session-observed.json',Path(__file__).resolve(),U/'code/test_observed.py']
    save(EXTRA_FREEZE,dict(frozen=datetime.now(timezone.utc).isoformat(),original=hd(CORRECTED),
        policy='Same observed correction in Instant and Short. Packaging after V30Observed score. Existing online runtime traces bind all seeds and ordered IDs.',
        arms=NAMES,sha256={str(p.relative_to(U)):hd(p)for p in paths}))
def run_export():
    assert read(CORRECTED)['sha256']==manifest() and hashes()==read(STAMP)['sha256']
    assert all(hd(U/p)==h for p,h in read(EXTRA_FREEZE)['sha256'].items())
    trace=read(U/'qa/session-observed.json')
    assert trace['freeze']==hd(CORRECTED)
    rt=Corrected();checked=0
    for scene in all_scenes:
        for group,ref in GROUPS.items():
            test=[e for e in trace['tests']if e['scene']==scene and e['group']==ref]
            if not test:continue
            out={n:[] for n in NAMES};events=[]
            for label,m in NAMES.items():
                for x in [e for e in test if e['mode']==m]:
                    assert x['q']==len(out[label])
                    b=dict(scene=scene,mode=m,prompts=[dict(id=x['seed'],label=1)])
                    r=rt.process('click',b)
                    assert r['reference']==KEY and r['sha']==x['sha'] and x['cross']==r['cross'] and x['fired']==r['fired']
                    a=pack(np.asarray(r['ids'],dtype=np.int32),r['n'])
                    out[label].append(a)
                    checked+=1
                    events.append(dict(x,method=label,packed=sha(a)))
            arrays={k:np.stack(v)for k,v in out.items()}
            p=U/group/f'{scene}.npz';p.parent.mkdir(exist_ok=True)
            with p.with_suffix('.part').open('wb')as f:np.savez_compressed(f,**arrays)
            parent=read(U/f'qa/{ref}.json')
            save(U/f'metrics/{group}/{scene}.json',dict(scene=scene,n=r['n'],xyz=r['xyz_sha'],token=r['token_sha'],freeze=hd(EXTRA_FREEZE),
                 seeds=parent['seedsha'],count=len(events)//2,arrays={k:sha(v) for k,v in arrays.items()},events=events))
            p.with_suffix('.part').replace(p)
        print(scene,checked,flush=True)
    rt.close()
    assert checked==546 and all(hd(U/p)==h for p,h in read(EXTRA_FREEZE)['sha256'].items())
    for group,ref in GROUPS.items():
        parent=read(U/f'qa/{ref}.json')
        save(U/f'qa/{group}.json',dict(seedsha=parent['seedsha'],freeze=hd(EXTRA_FREEZE),count=parent['count'],
             sha256={s:hd(U/f'{group}/{s}.npz')for s in parent['sha256']}))
if __name__=='__main__':
    if not EXTRA_FREEZE.exists():seal()
    run_export()
