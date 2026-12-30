"""Finite optimal stopping on activities, independent of full-path length.
Only the label (B camera current projection) sees the other camera subset."""
from pathlib import Path
import sys
T33=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(T33/'code'))
from score33 import *
from ranked import Ranked
from decoder import Decoder
def sealed(event,args):
    train_guard(event,args)
    if event=='open' and isinstance(args[0],str) and any(k in args[0]for k in ('/timejudge/','/limits/','/confirm/','/metrics/atlas/','/supplement/replay','/studio/','/sam/','/triple/old/')):raise PermissionError(args[0])
def sensory(d,seed):
    valid=d['known'].clone();valid[seed]=False
    val=d['x'].clamp_min(0)*valid
    r=val.square()
    return valid.float(),r,r.norm().clamp_min(1.e-7)
def series(k,o,obs,d,first,second=None):
    # Independently computable from the first t waves. No future spike, final depth or final choice.
    order=gpu(o['ids']);times=gpu(o['ticks'])
    u,energy,norm=first
    v=u[order];r=energy[order]
    tick=np.unique(o['ticks'],return_counts=True)[1];end=gpu(np.cumsum(tick)-1)
    def cum(z):return z.double().cumsum(0)[end].float()
    def inc(z):return t.diff(z,prepend=t.zeros_like(z[:1]))
    m=cum(v);n=cum(t.ones_like(v));ids=t.arange(len(n),device='cuda')
    a=inc(m);w=inc(n)
    denom=m.clamp_min(1);step=a.clamp_min(1)
    E=cum(r)
    q=E/(denom.sqrt()*norm)
    x=[ids.log1p(),w.log1p(),n.log1p(),w/n,m/n,q,inc(q),cum(gpu(o['needs']).float())/n]
    for z in [r,r.square(),d['cross'][order],d['near'][order],d['debt'][order]]:
        s=cum(v*z)
        x.extend([s/denom,inc(s)/step,inc(s)/step-s/denom])
    row=t.stack(x,1)
    X=t.cat([row,obs[None,:].expand(len(n),-1),t.nn.functional.one_hot(ids.long()*0+k,3).float()],1)
    if second is None:return cpu(X)
    vu,vr,vnorm=second
    y=cum(vr[order])/(cum(vu[order]).clamp_min(1).sqrt()*vnorm)
    return cpu(X),cpu(y)
@t.inference_mode()
def collect(s):
    dst=T33/f'clock/data/{s}.npz'
    if dst.exists():return
    path=T33/f'learn/models/{s}.json'
    assert hd(path)==read(T33/'lock.json')['archive'][s]
    cfg=read(path);e=scene(s);assert e.lock==cfg['source']
    R=apertures(e);g=cpu(e.g);a,b=Triple(e,R,A),Triple(e,R,H)
    X=[];Y=[];length=[];who=[]
    for c,alt in [(a,b),(b,a)]:
        m=cfg['models']['V33'];w=c.weights(m)
        for z in cfg['trace']['starts']:
            if z['group']!=c.sub:continue
            i=z['seed'];heads,d=c.run(i,m,w,g)
            obs=situation(c,d,i);r=sensory(d,i);q=sensory(alt.query(i),i)
            for k,o in enumerate(heads):
                x,y=series(k,o,obs,d,r,q)
                X.append(x);Y.append(y);length.append(len(x));who.append((i,k))
    assert not e.token.requires_grad and e.lock['token']==sha(cpu(e.token))
    assert len(length)==96 and np.isfinite(np.concatenate(X)).all()
    np.savez_compressed(dst,x=np.concatenate(X),y=np.concatenate(Y),length=length,who=who)
    print(s,sum(length),flush=True)
if __name__=='__main__':
    sys.addaudithook(sealed);setup()
    for s in all_scenes:collect(s);gc.collect();t.cuda.empty_cache()

