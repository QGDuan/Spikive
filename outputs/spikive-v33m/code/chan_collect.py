"""Collect continuous V43 per-channel contrasts. No masks, PCA, score, teacher or holdout."""
from m33base import *
sys.addaudithook(guard_train)
def guard(event,args):
 if event=='open'and isinstance(args[0],str) and any(k in args[0]for k in ('/labels/','/channels/','/masks/','/spikive-v33m/models/','/spikive-v33m/runtime/')):raise PermissionError(args[0])
sys.addaudithook(guard)
from tri import *
import gc
@t.inference_mode()
def run(s):
 path=DATA/f'contrast/{s}.npy'
 if path.exists():return
 path.parent.mkdir(exist_ok=True)
 cfg=baseline(s)
 e=scene(s);assert e.lock==cfg['source']
 with np.load(DATA/f'prefix/{s}.npz')as z:ii=gpu(z['idx']);sid=gpu(z['source_index'])
 roots=cfg['trace']['starts']
 q=gpu(np.array([r['seed']for r in roots],dtype='i8'))[sid]
 half=gpu(np.array([r['group'] for r in roots],dtype='i8'))[sid]
 tokens=e.token.reshape(15,4096,576);mu=tokens.mean(1);m2=tokens.square().mean(1)
 out=t.zeros((len(ii),576),device='cuda');num=t.zeros(len(ii),device='cuda')
 for a in range(15):
    src=e.obs[q,a];dst=e.obs[ii,a]
    ok=(src>=0)&(dst>=0)&((half&(1<<a))>0)
    v=e.token[src[ok].long()];x=e.token[dst[ok].long()]
    # E_u[(v-u)^2]-(v-x)^2 for the unmodified native, per-camera token bank.
    out[ok]+=m2[a]-x.square()+2*v*(x-mu[a])
    num[ok]+=1
 assert np.array_equal(cpu(num),np.load(DATA/f'prefix/{s}.npz')['rep_count'])
 y=cpu(out/num.clamp_min(1)[:,None]);assert np.isfinite(y).all()
 np.save(path,y)
 dump(M/f'qa/contrast/{s}.json',dict(scene=s,sha=file_sha(path),token=sha(cpu(e.token)),valid=int((num>0).sum()),rows=len(ii)))
 print(s,len(ii),int((num>0).sum()),flush=True)
if __name__=='__main__':
 setup()
 for s in sys.argv[1:] or SC:run(s);gc.collect();t.cuda.empty_cache()
