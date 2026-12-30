"""Continuous firing-current agreement in a second sensory exposure. No projection or masks."""
from sense import *
from train import train_guard
import gc
@t.inference_mode()
def gains(c,d,heads,seed):
    # Scores are normalized projections of the OTHER view's current on three unit
    # firing vectors in 3D. Removing the impulse eliminates a trivial one-point solution.
    x=d['x'];valid=d['known'].clone();valid[seed]=False
    n=valid.float().sum().clamp_min(1)
    m=(x*valid).sum()/n
    currents=t.stack([x-m,x.relu(),x.relu().square(),x.relu().pow(4)],1)*valid[:,None]
    den=currents.norm(dim=0).clamp_min(1.e-7)
    out=[]
    for h in heads:
        idx=gpu(h['ids'])
        num=valid[idx].sum()
        out.append(t.cat([num.reshape(1),currents[idx].sum(0)/(den*num.clamp_min(1).sqrt())]))
    return cpu(t.stack(out)).tolist()
@t.inference_mode()
def sample(s):
    path=T/f'supplement/data/{s}.json'
    if path.exists():return
    cfg=read(T/f'learn/models/{s}.json')
    e=scene(s);assert e.lock==cfg['source']
    params=cfg['models']['V33'];dst=cpu(e.g)
    R=apertures(e);a,b=Triple(e,R,A),Triple(e,R,H)
    points=[]
    for c,alt in [(a,b),(b,a)]:
        w=c.weights(params)
        for r in cfg['trace']['starts']:
            if r['group']!=int(c.sub):continue
            i=r['seed'];h,d=c.run(i,params,w,dst)
            points.append(dict(seed=i,group=r['group'],x=gains(c,d,h,i),y=gains(alt,alt.query(i),h,i),stats=describe(c,i,d,h)))
    assert len(points)==32 and sha(cpu(e.token))==e.lock['token']
    save(path,points);print(s,flush=True)
if __name__=='__main__':
 sys.addaudithook(train_guard);setup()
 for s in all_scenes:sample(s);gc.collect();t.cuda.empty_cache()
