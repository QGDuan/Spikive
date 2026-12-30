"""One 3D click, packed membership only. No access to the supervised or evaluation masks."""
from offline import *
import gc
panels={'main':'judge','confirm':'judge/confirm','clock':'timejudge'}
def packed(ids,n):
 x=np.zeros(n,'u1');x[ids]=1
 return np.packbits(x)
@t.inference_mode()
def infer(s):
 start=now();t.cuda.reset_peak_memory_stats()
 f=Model(s);load_ms=now()-start
 for b,path in panels.items():
    dest=M/f'predictions/{b}/{s}.npz'
    if dest.exists():continue
    dest.parent.mkdir(parents=True,exist_ok=True)
    p=SRC/path/'new-seeds.json'
    assert file_sha(p)==read(M/'lock.json')['panels'][b]
    seeds=read(p)[s]
    arrays=defaultdict(list);events=[];regression=[]
    for k,arms in ARMS.items():
        f.prepare(k)
        for q,i in enumerate(seeds):
            tic=now();state=f.respond3(i,k)
            elapsed=now()-tic
            if k=='V33':regression.append(sha(f.choose(i,k,state,report=False)['ids']))
            for arm in arms:
                level=LEVEL.get(arm,'auto')
                tic=now();out=f.decide(i,k,state,level)
                dt=elapsed+now()-tic
                ids=out['ids']
                assert ids[0]==i and len(ids)==len(np.unique(ids))
                array=packed(ids,f.n)
                arrays[arm].append(array)
                events.append(dict(method=arm,q=q,seed=i,n=len(ids),sha=sha(ids),member=sha(array),ms=dt,propagate_ms=out['propagate_ms'],
                    depth=int(out['ticks'][-1]),touch=int(out['seen'].sum()),events=out['events'],blocked=int(out['block'].sum()),cross=int(out['needs'].sum()),hierarchy=out['hierarchy']))
            del state
    assert len(arrays)==11 and len(events)==11*len(seeds)
    assert sha(cpu(f.e.token))==f.e.lock['token']
    with dest.with_suffix('.npztmp').open('wb') as z:np.savez_compressed(z,**{k:np.stack(v)for k,v in arrays.items()})
    dump(dest.with_suffix('.json'),dict(scene=s,methods=list(arrays),source=f.e.lock,n=f.n,events=events,regression=regression,init_ms=load_ms,MiB=t.cuda.max_memory_reserved()//2**20))
    dest.with_suffix('.npztmp').replace(dest)
 print(s,round(now()-start),round(load_ms),t.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
 setup()
 for s in sys.argv[1:] or SC:infer(s);gc.collect();t.cuda.empty_cache()
