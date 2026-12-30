"""Sealed 3D inference. No view selection data, reference targets, or calibrated test scores."""
from model30 import *
from datetime import datetime,timezone

ARMS={'V30':'V30','Instant':'Instant','Short':'Short','V43Root':'Old',
      'NoScale':'NoScale','NoGain':'NoGain','NoCenter':'NoCenter','FreeScale':'FreeScale'}
STAMP=U/'qa/freeze.json'
HASH='57ef55f080ed360d220bb6eda4f372d21daca07f0a6e0283278a7e9a084086f6'

def old(s):
    return V35/(f'metrics/extraFit/{s}.json' if s in plan else f'metrics/bankfit/{s}_V43.json')
def hashes():
    files=[U/'code'/k for k in ('model30.py','learn30.py','io30.py','persistence.py','session.py',
                                 'event30.cpp','event30.so','hold.py')]
    files+=sorted((V35/'code').glob('*.py'))+sorted((V35/'code').glob('*.so'))
    files+=[U/f'data/{s}.json' for s in all_scenes]+[old(s) for s in all_scenes]
    return {str(f.relative_to(U.parents[1])):hd(f) for f in files}
def seal():
    assert not STAMP.exists()
    assert len(all_scenes)==28 and len(set(all_scenes))==28
    assert hd(U.parent/'judge/seeds.json')==HASH
    d=dict(frozen=datetime.now(timezone.utc).isoformat(),policy='V30 fixed for all scenes. Development candidate C on legacy 71 only.',
           model='Tied',center=.25,trigger='B + G*M/(1+M) >= 0 at event tick',arms=ARMS,sha256=hashes(),seed_order=HASH)
    save(STAMP,d)
    print('frozen',hd(STAMP),flush=True)
def base(f):
    m=read(old(f.s));assert m['source']==f.e.lock
    p=m['training']['Joint']['parameters']
    f.models['Old']=dict(b=p['b'],pair=p['beta_pair'],seed=p['beta_seed'],G=p['G'],rho=p['rho'],edge=p['w_edge'],emit=p['w_send'])
    for k in f.models:f.prepare(k)
def pack(ids,n):
    x=np.zeros(n,np.uint8);x[ids]=1
    assert len(ids)==x.sum()
    return np.packbits(x,bitorder='big')
def regression(f):
    s=f.s
    if s not in SCENES:return 0
    seeds=read(V35/'seeds.json')[s]
    for mode,path,key in [('V30',U/f'dev/ref/{s}.npz','C'),('Old',V35/f'locked/{s}.npz','NoMask')]:
        with np.load(path)as z:ref=z[key]
        assert len(ref)==len(seeds)
        for i,seed in enumerate(seeds):
            out=f.one(seed,mode,check=True)
            assert np.array_equal(pack(out['ids'],f.n),ref[i]),(s,seed,mode)
    return len(seeds)
@t.inference_mode()
def export(s,group,seeds,seedhash):
    tic=now()
    f=Field(s)
    ms=now()-tic
    base(f)
    n=f.n
    dev=regression(f) if group=='predictions' else 0
    outdir=U/group
    outdir.mkdir(exist_ok=True)
    bits={k:[]for k in ARMS};rows=[]
    for q,seed in enumerate(seeds):
        assert type(seed)==int and 0<=seed<n
        for name,mode in ARMS.items():
            tic=now()
            r=f.one(seed,mode)
            ms_click=now()-tic
            ids=r['ids'];x=pack(ids,n)
            assert ids[0]==seed and (r['ticks'][1:]>=r['ticks'][:-1]).all()
            if mode in ('Instant','NoGain'):assert r['needs'].sum()==0
            bits[name].append(x)
            rows.append(dict(q=q,seed=seed,method=name,fired=len(ids),ticks=int(r['ticks'][-1]),updates=r['updates'],
                             events=r['events'],cross=int(r['needs'].sum()),seen=int(r['seen'].sum()),blocked=int(r['block'].sum()),
                             retained=r['rho'],scale_z=r['scale_z'],observed=r['observed'],sha=sha(ids),packed=sha(x),
                             propagate_ms=r['propagate_ms'],query_ms=ms_click))
    assert sha(cpu(f.e.token))==f.e.lock['token']
    output={k:np.stack(v)for k,v in bits.items()}
    path=outdir/f'{s}.npz'
    with path.with_suffix('.part').open('wb') as w:np.savez_compressed(w,**output)
    with np.load(path.with_suffix('.part'))as z:
        assert set(z.files)==set(ARMS) and all(np.array_equal(z[k],v)for k,v in output.items())
    save(U/f'metrics/{group}/{s}.json',dict(scene=s,n=n,xyz=f.e.lock['xyz'],token=f.e.lock['token'],freeze=hd(STAMP),seeds=seedhash,
        count=len(seeds),old_dev_exact_per_arm=dev,build_ms=ms,reserved_MiB=t.cuda.max_memory_reserved()//2**20,
        arrays={k:sha(v)for k,v in output.items()},events=rows))
    path.with_suffix('.part').replace(path)
    print(s,group,len(seeds),'old replay',dev,'MiB',t.cuda.max_memory_reserved()//2**20,flush=True)
def run(group):
    assert group in ('predictions','extra')
    d=read(STAMP)
    assert d['arms']==ARMS and d['sha256']==hashes()
    seedfile=U.parent/'judge'/('seeds.json' if group=='predictions'else 'extra/seeds.json')
    seedhash=hd(seedfile)
    if group=='predictions':assert seedhash==HASH
    points=read(seedfile)
    assert set(points)<=set(all_scenes)
    if group=='predictions':assert len(points)==28 and sum(map(len,points.values()))==250
    gpu_setup()
    for s,seeds in points.items():
        if not seeds:continue
        export(s,group,seeds,seedhash)
        t.cuda.empty_cache()
    assert hd(seedfile)==seedhash and d['sha256']==hashes()
    save(U/f'qa/{group}.json',dict(seedsha=seedhash,freeze=hd(STAMP),count=sum(map(len,points.values())),
         sha256={s:hd(U/f'{group}/{s}.npz')for s,v in points.items()if v}))
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:run(sys.argv[1])
