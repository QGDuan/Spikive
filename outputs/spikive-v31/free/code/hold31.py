"""Freeze the V31 method on historical trials, then emit bit sets only from 3D IDs."""
from core31 import *
from datetime import datetime,timezone
from collections import defaultdict
import os,gc
STAMP=U/'qa/freeze.json'
ARMS=['V31','V30Observed','Instant','Short','NoLaunch','NoScale','NoGain','OnePass']
GROUPS={'predictions':'seeds.json','extra':'extra/seeds.json','new':'new-seeds.json','new-extra':'extra-new-seeds.json','reserve':'reserve/seeds.json','new-reserve':'reserve-new-seeds.json','peak':'peak-seeds.json','peak-extra':'extra-peak-seeds.json','peak-reserve':'reserve-peak-seeds.json'}
J=U.parent/'judge'
def stamp():
    keep=[U/f'code/{k}'for k in ['core31.py','source31.py','learn31.py','match31.py','train31.py','session.py','hold31.py']]
    keep+=[OLD/f'code/{k}'for k in ['io30.py','model30.py','learn30.py','observed.py','persistence.py','event30.so','event30.cpp']]
    keep+=[OLD/f'data/{s}.json'for s in all_scenes]+[U/f'data/{s}.json'for s in all_scenes]
    keep+=sorted((U/'xyz').glob('*.npy'))+sorted((U/'ablation').glob('*.json'))+[U/'qa/primary-freeze.json']
    keep+=sorted((U/'metrics').glob('dev-*/summary.csv'))
    return {str(k.relative_to(U.parents[1])):hd(k)for k in keep}
def seal_primary():
    primary=U/'qa/primary-freeze.json'
    assert not primary.exists() and not STAMP.exists()
    for s in all_scenes:
        d=read(U/f'work/final/{s}.json')
        p=d['models']['OnePass']
        assert p['policy']=='Spectrum' and p['parameters']['G']>0 and d['trace'][0]['mismatch']==0
        save(U/f'data/{s}.json',dict(scene=s,source=d['source'],default='OnePass',models={'OnePass':p}))
    files=[U/f'data/{s}.json'for s in all_scenes]+[U/f'code/{k}'for k in ('core31.py','source31.py','session.py','learn31.py','train31.py','hold31.py')]
    files+=sorted((U/'xyz').glob('*.npy'))
    save(primary,dict(frozen=datetime.now(timezone.utc).isoformat(),method='OnePass',policy='Spectrum',
                      sha256={str(k.relative_to(U)):hd(k)for k in files}))
    print('primary',hd(primary),flush=True)
def seal(chosen):
    assert not STAMP.exists() and len(all_scenes)==28
    assert chosen=='OnePass'
    assert all(hd(U/k)==v for k,v in read(U/'qa/primary-freeze.json')['sha256'].items())
    if chosen=='OnePass':ARMS[-1]='Refreshed'
    for s in all_scenes:
        d=read(U/f'work/paired/{s}.json')
        assert d['source']==read(OLD/f'data/{s}.json')['source']
        d['default']=chosen
        assert all(z['policy']=='Spectrum' for z in d['models'].values())
        assert read(U/f'data/{s}.json')['models']['OnePass']==d['models']['OnePass']
        save(U/f'ablation/{s}.json',d)
    save(STAMP,dict(frozen=datetime.now(timezone.utc).isoformat(),default=chosen,policy='Spectrum',arms=ARMS,
                    rule='A single physically observed 3D seed with true event replay. Selection on V30 development clicks only. No evaluation input in training.',
                    base='V30Observed',sha256=stamp()))
    print('frozen',hd(STAMP),flush=True)
def summarize(r,seed,key,q,ms,n,f):
    ids=r['ids'];ticks=r['ticks']
    assert 0<=int(ids.min()) and int(ids.max())<n and ids[0]==seed and ticks[0]==0
    assert (ticks[1:]>=ticks[:-1]).all()
    if key in ('Instant','NoGain'):assert not r['needs'].any()
    return dict(q=q,seed=seed,method=key,fired=len(ids),ticks=int(ticks[-1]),updates=r['updates'],
           observed=r['observed'],retention=r['rho'],events=r['events'],cross=int(r['needs'].sum()),
           seen=int(r['seen'].sum()),blocked=int(r['block'].sum()),scale_z=r['scale_z'],first=int((ticks==1).sum()),
           sha=sha(ids),overlap_views=int((f.visible_bits[ids]&f.visible_bits[seed]!=0).sum()),
           propagate_ms=r['propagate_ms'],query_ms=ms)
@t.inference_mode()
def export(scene,groups):
    start=now()
    f=Field(scene)
    build=now()-start
    f.visible_bits=cpu(f.e.f)
    controls=read(U/f'ablation/{scene}.json')
    assert controls['first_model_exact']and controls['source']==f.e.lock
    for name,k in controls['models'].items():
        f.policy[name]=k['policy'];f.models[name]=k['parameters']
    old=read(OLD/f'data/{scene}.json');assert old['source']==f.e.lock
    f.models['V30Observed']=old['models']['Tied']['parameters']
    f.policy['V30Observed']='Local'
    f.models['Refreshed']=f.models['Compress']
    f.policy['Refreshed']=f.policy['Compress']
    for name in ARMS:f.prepare(f.recipe(name)[0])
    for group,(seeds,digest)in groups.items():
        if not seeds.get(scene):continue
        rows=[];outputs=defaultdict(list);seen=[];blocked=[]
        for q,seed in enumerate(seeds[scene]):
            assert type(seed)==int and 0<=seed<f.n
            for key in ARMS:
                tic=now()
                r=f.one(seed,key)
                ms=now()-tic
                if key=='V31':
                    if group=='new':
                        assert (r['block']<=r['seen']).all()
                        assert r['seen'][r['ids']].all() and not r['block'][r['ids']].any()
                        seen.append(np.packbits(r['seen'],bitorder='big'))
                        blocked.append(np.packbits(r['block'],bitorder='big'))
                    check=f.one(seed,key,check=True)
                    assert np.array_equal(r['ids'],check['ids'])
                a=pack(r['ids'],f.n)
                entry=summarize(r,seed,key,q,ms,f.n,f)
                rows.append(dict(entry,packed=sha(a)))
                outputs[key].append(a)
        arrays={k:np.stack(v)for k,v in outputs.items()}
        path=U/group/f'{scene}.npz'
        path.parent.mkdir(exist_ok=True)
        partial=path.with_suffix('.partial')
        with partial.open('wb')as h:np.savez_compressed(h,**arrays)
        with np.load(partial)as z:
            assert set(z.files)==set(ARMS) and all(np.array_equal(z[k],a)for k,a in arrays.items())
        save(U/f'metrics/{group}/{scene}.json',dict(scene=scene,n=f.n,xyz=f.e.lock['xyz'],token=f.e.lock['token'],freeze=hd(STAMP),seeds=digest,
             count=len(seeds[scene]),build_ms=build,reserved_MiB=t.cuda.max_memory_reserved()//2**20,
             arrays={k:sha(v)for k,v in arrays.items()},events=rows))
        if group=='new':
            (U/'touch').mkdir(exist_ok=True)
            np.savez_compressed(U/f'touch/{scene}.npz',seen=np.stack(seen),blocked=np.stack(blocked))
        partial.replace(path)
        print(scene,group,len(seeds[scene]),'MiB',t.cuda.max_memory_reserved()//2**20,flush=True)
    assert sha(cpu(f.e.token))==f.e.lock['token']
def run(names):
    m=read(STAMP)
    if m['default']=='OnePass':ARMS[-1]='Refreshed'
    assert m['sha256']==stamp()and m['arms']==ARMS
    groups={}
    for g in names:
        path=J/GROUPS[g]
        d=read(path)
        assert set(d)<=set(all_scenes)
        if g in ('reserve','new-reserve','peak-reserve'):assert sum(map(len,d.values()))>0
        else:assert sum(map(len,d.values()))==(50 if g in ('extra','new-extra','peak-extra')else 162)
        groups[g]=(d,hd(path))
    setup()
    for s in all_scenes:
        if any(pts.get(s)for pts,h in groups.values()):
            export(s,groups)
            t.cuda.empty_cache()
    assert m['sha256']==stamp()
    for g,(d,k)in groups.items():
        assert k==hd(J/GROUPS[g])
        save(U/f'qa/{g}.json',dict(seedsha=k,freeze=hd(STAMP),count=sum(map(len,d.values())),
             sha256={s:hd(U/f'{g}/{s}.npz')for s,points in d.items()if points}))
if __name__=='__main__':
    if sys.argv[1]=='seal-primary':seal_primary()
    elif sys.argv[1]=='seal':seal(sys.argv[2])
    else:run(sys.argv[1:])
