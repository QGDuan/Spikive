"""Single deployed-style method, no shared query, no 12-way batched propagation, no network."""
from click import *
from time import perf_counter,process_time
from pathlib import Path
import csv,gc,os
def run():
 setup();out=Path(os.environ.get('V33M_SPEED',M/'qa/speed'))
 out.mkdir(parents=True,exist_ok=True)
 for s in SC:
    dst=out/f'{s}.csv'
    if dst.is_file():continue
    t.cuda.reset_peak_memory_stats();t0=perf_counter()
    model=Online(s,'TC576')
    model.prepare('V33')
    t.cuda.synchronize();load_ms=(perf_counter()-t0)*1e3;results=[]
    for panel in ('main','confirm','clock'):
        path=M/f'chpred/{panel}/{s}'
        events=[e for e in read(path.with_suffix('.json'))['events'] if e['method']=='TC576']
        with np.load(path.with_suffix('.npz')) as z:reference=z['TC576']
        for idx,ev in enumerate(events):
            assert idx==ev['q']
            points=[[ev['seed'],1]]
            t.cuda.synchronize();cpu=process_time();a=perf_counter()
            ans=model.query3d(points)
            t.cuda.synchronize();elapsed=(perf_counter()-a)*1000;core=(process_time()-cpu)*1000
            ids=np.asarray(ans['ids'])
            ref=np.nonzero(np.unpackbits(reference[idx]))[0]
            xor=np.setxor1d(ids,ref,assume_unique=True).size
            results.append(dict(scene=s,batch=panel,i=idx,seed=ev['seed'],cold=int(len(results)==0),load_ms=load_ms,query_ms=elapsed,cpu_ms=core,cpu_percent=100*core/elapsed,propagate_ms=ans['propagate_ms'],size=len(ids),original=len(ref),xor=xor,level=ans['hierarchy']['selected'],old_level=ev['hierarchy']['selected'],sha_match=int(ans['sha']==ev['sha']),mem_MiB=t.cuda.max_memory_reserved()/2**20))
    with dst.with_suffix('.tmp').open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    dst.with_suffix('.tmp').replace(dst)
    print(s,len(results),sum(a['xor']for a in results),round(load_ms),flush=True)
    del model;gc.collect();t.cuda.empty_cache()
if __name__=='__main__':run()
