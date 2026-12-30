"""Frozen V33 prefix replay. The only added tensors are the target point and source indices."""
from m33base import *
sys.addaudithook(guard_train)
from train import *
import gc
def collect(s):
 path=DATA/f'prefix/{s}.npz'
 if path.exists():return
 original=baseline(s)
 setup()
 start=now()
 t.cuda.reset_peak_memory_stats()
 e=scene(s);R=apertures(e);a=Triple(e,R,A);b=Triple(e,R,H)
 assert e.lock==original['source'] and not e.token.requires_grad
 rec=[]
 import train
 old=train.prefix
 def track(n,dst,out,chosen,early=0):
    pre=old(n,dst,out,chosen,early)
    rec.append((int(out['ids'][0]),chosen.copy()))
    return pre
 train.prefix=track
 try:r,log=train.traces(e,a,b,probe(a))
 finally:train.prefix=old
 assert log==original['trace'],(s,log['rows'],log['mismatch'])
 assert len(rec)==len(log['starts']) and [i for i,j in rec]==[row['seed'] for row in log['starts']]
 assert sha(cpu(e.token))==original['source']['token']
 design=original['fit']['V33']['design']
 match=fit(r,'V33',design)
 reference=original['models']['V33']
 err=max(abs(v-reference[k]) for k,v in match['parameters'].items())
 assert err<1.e-5,(err,s)
 r1={k:cpu(v) for k,v in r.items() if k!='phase'}
 r1.update(idx=np.concatenate([j for i,j in rec]),source_index=np.repeat(np.arange(len(rec)),[len(j) for i,j in rec]))
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**r1)
 path.with_suffix('.tmp').replace(path)
 q=dict(scene=s,rows=log['rows'],edges=log['edges'],mismatch=log['mismatch'],params_max_err=err,token=original['source']['token'],digest=file_sha(path),grad_error=match['grad_error'],ms=now()-start,MiB=t.cuda.max_memory_reserved()//2**20)
 dump(M/f'qa/reproduce/{s}.json',q)
 print(s,q['rows'],q['params_max_err'],round(q['ms']),q['MiB'],flush=True)
if __name__=='__main__':
 for sc in (sys.argv[1:] or ['d_kitchen']+[i for i in SC if i!='d_kitchen']):
    collect(sc);gc.collect();t.cuda.empty_cache()
