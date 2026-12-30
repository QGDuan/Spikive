"""Read-only reconstruction of the V32 training and decode equations, sampled only at train seeds.
The V32 outputs inspected here are code and frozen coefficient files only, no new judge points."""
from pathlib import Path
from hashlib import sha256
import numpy as np,sys,os,csv
D=Path(__file__).resolve().parent
root=D.parent
tag=sys.argv[1] if len(sys.argv)>1 else 'pilot'
assert tag.isalnum()
forbid=('/judge/','/references/','/predictions/','/old/','/dev/','/policy/','/study/','/receiver/','/data10/','/masked/','/features32/')
def guard(event,args):
 if event!='open' or not isinstance(args[0],str):return
 path=Path(args[0]).absolute()
 if args[2]&(os.O_WRONLY|os.O_RDWR):
    if '/outputs/'in str(path) and not path.is_relative_to(D):raise PermissionError(path)
 elif ('/outputs/' in str(path) or '/Spikive/' in str(path)) and any(k in str(path)for k in forbid):raise PermissionError(path)
sys.addaudithook(guard)
sys.path.insert(0,str(root/'code'))
from fit32 import traces,scene,scales,Evidence,t,read,sha,gpu,cpu,A,H,ALL,keys,forward,all_scenes
t.set_num_threads(1)
t.cuda.set_per_process_memory_fraction(2910*2**20/t.cuda.get_device_properties(0).total_memory)
t.backends.cuda.matmul.allow_tf32=False
def direct(e,i,j,which,center,dev):
 # Explicitly enumerate both ordered view indices, independent of the triangular reduction.
 obs_i=e.obs[i];obs_j=e.obs[j]
 mask=((1<<t.arange(15,device='cuda'))&which)>0
 valid=(obs_i>=0)&(obs_j>=0)&mask
 n=valid.sum(1)
 x=e.tab[t.arange(15,device='cuda')[None,:],obs_i%4096,obs_j%4096].double()-center
 r=x/t.sqrt(x*x+dev.double().square()+1.e-12)*valid
 parts=r[:,:,None]*r[:,None,:].abs()*(~t.eye(15,device='cuda',dtype=t.bool))
 y=parts.sum((1,2))/(n*(n-1)).clamp_min(1)
 return y,n
def test_views(e,ctx,idx,seed,d):
 k=idx%16
 adj=e.g[idx,k]
 x,num=direct(e,idx,adj,ctx.sub,ctx.mean,ctx.sd)
 a,n=direct(e,idx,idx.new_full(idx.shape,seed),ctx.sub,d['alt'],ctx.sd)
 assert t.equal(n,d['counts'][idx])
 assert t.equal(t.where(n<2,d['cross'][idx],0.),t.zeros_like(d['cross'][idx]))
 assert t.equal(t.where(num<2,ctx.shared[idx,k],0.),t.zeros_like(d['cross'][idx]))
 werr=float((ctx.shared[idx,k]-x).abs().max());berr=float((d['cross'][idx]-a).abs().max())
 assert max(werr,berr)<2.e-6
 return dict(checked=len(idx),multiW=int((num>1).sum()),multiB=int((n>1).sum()),werr=werr,berr=berr)
@t.no_grad()
def single(s):
 cfg=read(root/f'{tag}/models/{s}.json')
 mode='V32'if'V32'in cfg['models']else'Full'
 raw=cfg['models'][mode];m={k:raw[k]for k in keys}
 e=scene(s);assert cfg['source']==e.lock
 R=scales(e);a=Evidence(e,R,A);b=Evidence(e,R,H)
 # Deliberately use learned W and B, including all nonzero terms, as the proposal.
 # No optimizer or update is run. The original trace uses a simpler proposal.
 traces32,log=traces(e,a,b,m)
 assert [d['seed'] for d in log['starts']]==[d['seed']for d in cfg['trace']['starts']]
 U=forward(gpu(np.array([m[k]for k in keys])),traces32)[0]
 mismatch=((U>=0)!=traces32['fired'])
 assert int(mismatch.sum())==log['mismatch']
 assert not mismatch.any()or U[mismatch].abs().max()<1.e-5
 sentinel=gpu(np.random.default_rng(2132).choice(e.n,4096,replace=False))
 c=Evidence(e,R,ALL)
 records=[]
 for context in [a,b,c]:
    seed=next(d['seed']for d in log['starts']if d['group']&context.sub)
    d=context.query(seed)
    records.append(test_views(e,context,sentinel,seed,d))
 assert sha(cpu(e.token))==e.lock['token']
 out=dict(scene=s,model=mode,coeff_hash=sha256((root/f'{tag}/models/{s}.json').read_bytes()).hexdigest(),
          **{k:log[k]for k in ('rows','edges','seeds','mismatch','launch','paired')},
          **{k:(max if k.endswith('err')else sum)(r[k]for r in records)for k in records[0]},
          **{k:m[k]for k in ('crossW','crossB','span','surface')},first_gain=m['launch'])
 print(s,log['rows'],log['mismatch'],out['werr'],out['berr'],t.cuda.max_memory_reserved()//2**20,flush=True)
 return out
if __name__=='__main__':
 rec=[]
 for s in all_scenes:
    rec.append(single(s));t.cuda.empty_cache()
 with (D/f'audit32-{tag}.csv').open('x')as f:
    w=csv.DictWriter(f,fieldnames=list(rec[0]));w.writeheader();w.writerows(rec)

