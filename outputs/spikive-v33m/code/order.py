"""Narrow single-column versus batched GEMM for the one output-order mismatch."""
from click import *
from chan_infer import sha
setup()
s='truck';model=Online(s,'TC576');seed=171759
ref=next(o for o in read(M/f'chpred/clock/{s}.json')['events'] if o['method']=='TC576' and o['seed']==seed)
with t.inference_mode():
 def run(m):
    d=model.ctx.query(seed)
    z=linear(model.e,seed,m,model.stats)[:,0].contiguous()
    d['term']=z
    heads,_=Decoder.branches(model,seed,'V33',d)
    return heads[-1],z
 a,g=run(model.term)
 b,h=run(model.term.expand(-1,12).contiguous())
 def time(z):
    x=np.full(model.n,-1,dtype='i4');x[z['ids']]=z['ticks'];return x
 u,v=time(a),time(b)
 print(json.dumps(dict(scene=s,seed=seed,order_single=sha(a['ids']),order_wide=sha(b['ids']),original=ref['sha'],xor=int(((u>=0)!=(v>=0)).sum()),timing=int((u!=v).sum()),examples=[[int(i),int(u[i]),int(v[i])]for i in np.flatnonzero(u!=v)[:4]],max_abs=float((g-h).abs().max())),indent=2))
