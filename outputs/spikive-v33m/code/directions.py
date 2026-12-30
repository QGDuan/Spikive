"""Frozen V33 prefix replay. The only added tensors are the target point and source indices."""
from m33base import *
sys.addaudithook(guard_train)
from train import *
import gc
def collect(s):
 path=DATA/f'edges/{s}.npz'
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
    rec.append((int(out['ids'][0]),chosen.copy(),pre[0],dst[pre[0]],pre[3]))
    return pre
 train.prefix=track
 try:r,log=train.traces(e,a,b,probe(a))
 finally:train.prefix=old
 assert log==original['trace'],(s,log['rows'],log['mismatch'])
 assert [i[0] for i in rec]==[h['seed']for h in log['starts']]
 pre=np.concatenate([item[2]for item in rec])
 dst=np.concatenate([item[3]for item in rec])
 row=np.repeat(np.arange(len(rec)),[len(item[2]) for item in rec])
 with np.load(DATA/f'prefix/{s}.npz')as q:
    assert np.array_equal(row,np.repeat(q['source_index'],q['num']))
    assert np.array_equal(cpu(r['syn']),q['syn']) and np.array_equal(cpu(r['wrep']),q['wrep'])
    assert np.array_equal(cpu(r['kernel']),q['kernel'])
    assert np.array_equal(cpu(r['num']),q['num'])
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.with_suffix('.tmp').open('wb')as f:np.savez(f,pre=pre,dst=dst,row=row)
 path.with_suffix('.tmp').replace(path)
 dump(M/f'qa/edge/{s}.json',dict(scene=s,sha=file_sha(path),n=len(row),ms=now()-start))
 print(s,len(pre),round(now()-start),flush=True)
if __name__=='__main__':
 for sc in (sys.argv[1:] or ['d_kitchen']+[i for i in SC if i!='d_kitchen']):
    collect(sc);gc.collect();t.cuda.empty_cache()
