"""Fit targets only: score the deployed single-point, all-camera path with training-camera votes."""
from m33base import *
sys.addaudithook(guard_train)
from decoder import *
from score33 import gains,inputs
import gc
@t.inference_mode()
def sample(s):
 out=M/f'quality/rows/{s}.json'
 if out.is_file():return
 p=DATA/f'labels/{s}.npz'
 cfg=read(M/f'models/{s}.json')
 assert cfg['sample']['labels']==file_sha(p)
 f=Decoder(s,cfg)
 with np.load(p,allow_pickle=False) as a:
    labels=a['yes'][:,3].copy();den=a['den'];seeds=a['seeds']
 assert seeds.tolist()==[r['seed'] for r in baseline(s)['trace']['starts']]
 rows=[]
 start=now()
 for j,seed in enumerate(seeds.tolist()):
    known=den[j]>0;known[seed]=False
    if not known.any():continue
    target=labels[j].astype('f8')/np.maximum(den[j],1)
    target[~known]=0.
    ysum=target.sum()
    if ysum==0:continue
    d=f.ctx.query(seed)
    for mode in ('V33','V33M'):
        heads,_=f.branches(seed,mode,d)
        x=describe(f.ctx,seed,d,heads)
        a,b=inputs(x,gains(f.ctx,d,heads,seed))
        y=[];nn=[]
        for h in heads:
            ix=h['ids'];hit=target[ix].sum()
            nn.append(len(ix))
            y.append(float(hit/(ysum+known[ix].sum()-hit)))
        rows.append(dict(mode=mode,seed=seed,slot=j,q=a.tolist(),p=b.tolist(),y=y,n=nn,auto=int(f.gate.decision(x)[0])))
 assert sha(cpu(f.e.token))==cfg['source']['token']
 print(s,len(rows),round(now()-start),np.mean([r['n'][-1]for r in rows]),flush=True)
 dump(out,rows)
if __name__=='__main__':
 setup()
 for s in sys.argv[1:] or ['d_kitchen']+[s for s in SC if s!='d_kitchen']:
    sample(s);gc.collect();t.cuda.empty_cache()
