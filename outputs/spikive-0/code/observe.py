"""Continuous cross-view training signal for observed send-receive pairs. No masks or prompted answers."""
from base import *
branch=sys.argv[1]
assert branch in ('U','M')
guard(branch)
import torch as t
@t.no_grad()
def run(s):
 p=N/f'fit/observed/{branch}/{s}.json'
 if p.exists():return
 q=inputs(s);cache=E/f'trace/{branch}/{s}';rec=read(cache/'meta.json')
 a=np.fromfile(cache/'rows','d').reshape(-1,8)
 assert sha(a)==rec['hs']['rows'] and q['anchors']==rec['starts']
 row=a[:,0].astype('i4');j=a[:,1].astype('i4')
 seeds=np.array(q['anchors'])
 out=np.zeros((len(a),2),'f8');thresholds=[]
 path=root(s)/f'eval/rays/{s}.npz'
 assert hs(path)==q['rays']
 with np.load(path)as z:
    v,xy,peak=z['views'],z['xy'],z['peak']
 for k,m in enumerate(q['cameras']):
    assert v[k]==m['view']
    known=(peak[k,j]>0)&(peak[k,seeds[row]]>0)
    w,h=m['size']
    cell=np.minimum((xy[k].astype('f8')+.5)*[64/w,64/h],63).astype('i8')
    addr=cell[:,0]+cell[:,1]*64
    z=np.load(tok(s,v[k]))
    assert sha(z)==m['hash']
    x=t.nn.functional.normalize(t.tensor(z.reshape(-1,576),dtype=t.float32,device='cuda'))
    # The W14 two-population current scale, measured independently from this training exposure.
    i=t.arange(len(x),device=x.device)
    near=(x*x[i^1]).sum(1);far=(x*x[((i*2654435761)%(2**32))%len(x)]).sum(1)
    bins=t.histc(far,256,-1,1)-t.histc(near,256,-1,1)
    th=(int(bins[128:].cumsum(0).argmax())+1)/128
    if th>=1:th=.85
    thresholds.append(th)
    query=x[t.tensor(addr[seeds],device='cuda')]
    scores=t.sigmoid(4*((query@x.T)-th)/max(.05,1-th)).cpu().numpy()
    out[:,0]+=scores[row,addr[j]]*known;out[:,1]+=known
 x=E/f'obs/{branch}/{s}.npy';x.parent.mkdir(exist_ok=True,parents=True)
 np.save(x,out);known=out[:,1]>0
 mask=out[known,0]/out[known,1];z=a[known,6]
 y=dict(scene=s,branch=branch,rows=len(a),observed=int(known.sum()),sha=hs(x),source=rec['hs']['rows'],thresholds=thresholds,mean=mask.mean(),fired=z.mean(),positive=(mask*z).sum()/z.sum(),negative=(mask*(1-z)).sum()/(1-z).sum())
 save(p,y)
 print(s,len(a),int(known.sum()),*[round(y[k],3)for k in ('mean','fired','positive','negative')],flush=True)
if __name__=='__main__':
 t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.17)
 t.backends.cuda.matmul.allow_tf32=False
 for s in sys.argv[2:] or scenes:
    for i in range(120):
        if (E/f'trace/{branch}/{s}/meta.json').exists():break
        time.sleep(1)
    run(s)
