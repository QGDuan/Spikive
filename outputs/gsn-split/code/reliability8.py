"""Learn when to relax the proposal penalty, solely from disjoint observation folds.
The learned head runs only on disagreements of two fixed stop decisions.
It interpolates physical and proposal-weighted co-observation. No identity inputs.
"""
import ctypes as ct,functools,gc,tempfile,subprocess,sys,json
from pathlib import Path
import numpy as np
import base8 as b
from anchor8 import Anchor

@functools.lru_cache(None)
def core():
    # In probe records only, recycle two deterministic columns (cos^2 and w>0).
    # Stop inference still uses every original input, bit for bit.
    s=(b.j.HERE/'code/pulse6.cpp').read_text()
    for a,c in [
        ('float unobserved=1,','float physical=1,unobserved=1,'),
        ('unobserved*=1.f-z.a*c;', 'physical*=1.f-z.conf*c; unobserved*=1.f-z.a*c;'),
        ('evidence[2]=(2*t-a)*maxA;', 'evidence[2]=(2*t-a)*maxA; evidence[3]=1-physical;'),
        ('x[23]=sa/k;', 'x[23]=sa/k; if(!evidence){x[1]=1-unobserved; x[6]=1-physical;}'),
        ('float x[D],info[3];','float x[D],info[4];'),
        ('if(mode==7)value=', '''if(mode==11){
         value=p*info[0]-.5f;
         if(value<0 && p*info[3]>=.5f){
            x[1]=info[0]; x[6]=info[3];
            float r=1.f/(1.f+std::exp(-model[1].infer(x)));
            value=p*(info[0]+r*(info[3]-info[0]))-.5f;
         }
       }
       if(mode==7)value=''')]:
        if s.count(a)!=1:raise RuntimeError(a)
        s=s.replace(a,c)
    with tempfile.TemporaryDirectory()as td:
        p=Path(td)
        (p/'core.cpp').write_text(s)
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fno-strict-aliasing','-fopenmp','-fPIC','-shared',str(p/'core.cpp'),'-o',str(p/'core.so')],check=True)
        lib=ct.CDLL(str(p/'core.so'))
        for name in ('open6','close6','infer6','probes6'):
            f,g=getattr(lib,name),getattr(b.j.native(),name)
            f.argtypes=g.argtypes;f.restype=g.restype
        return lib

def bind(z,name=None):
    newlib=core()
    if name:
        d=b.MODELS/(name+'_refine_cascade')
        raw=(d/'reliability.bin').read_bytes()
        proof=json.loads((d/'reliability.json').read_text())
        assert proof['sha256']==b.j.digest(raw) and proof['stop']==b.j.digest(z.params['joint']) and len(raw)==417*4
        z.params['joint']=np.concatenate([z.params['joint'],np.frombuffer(raw,'<f4')])
    z.lib.close6(z.ptr);z.lib=newlib
    z.ptr=z.lib.open6(z.p.remote.ctypes.data,z.p.buf,z.p.model.ctypes.data,z.surface.ctypes.data,z.f.f.ctypes.data,z.threads)
    return z

def dataset(name):
    from scipy.special import expit
    dest=b.MODELS/(name+'_refine_cascade')
    stop=np.fromfile(dest/'stop.bin','<f4')
    fold=[]
    with tempfile.TemporaryDirectory(dir=b.TMP)as td:
        for sc in b.plan:
            z=b.open_scene(sc,name+'_refine')
            info=json.loads((dest/f'surface_{sc}.json').read_text())
            assert z.frozen_sha==info['semantics']
            z.prompts=Anchor(z,b.MODELS/(name+'_refine'),True)
            bind(z)
            b.j.probe(sc,decoder=z,dest=Path(td))
            z.prompts=None
            del z;gc.collect()
            with np.load(Path(td)/f'train6_{sc}.npz')as data:
                ids=data['seeds'][data['group']]
                val=(ids.astype('int64')*2654435761%4294967296)%8==0
                a=data['x']
            for k in (0,1):
                x,t=a[:,k],a[:,1-k]
                base=x.copy()
                base[:,1]=x[:,0]**2;base[:,6]=(x[:,3]>0)
                p=expit(np.maximum(0,base@stop[16:400].reshape(24,16)+stop[:16])@stop[400:416]+stop[-1])
                # Only a disputed transition with *observable* reciprocal evidence
                # in the other fold is eligible. Unknown is not a negative.
                good=(p*x[:,1]<.5)&(p*x[:,6]>=.5)&(t[:,23]>0)&(t[:,14]>0)&(t[:,18]>0)
                y=(t[:,20]*t[:,21]).clip(0,1)
                fold.append((x[good],y[good],t[good,18],val[good]))
    return [np.concatenate(m)for m in zip(*fold)]

def train(name):
    import torch
    from torch import nn
    from torch.nn.functional import binary_cross_entropy_with_logits as bce
    torch.set_num_threads(1);torch.manual_seed(312)
    dest=b.MODELS/(name+'_refine_cascade')
    x,y,w,val=[torch.from_numpy(arr)for arr in dataset(name)]
    tr,va=torch.where(~val)[0],torch.where(val)[0]
    print('samples',name,len(tr),len(va),float(y[tr].mean()),flush=True)
    assert len(va)>0 and len(tr)>0
    mu,sd=x[tr].mean(0),x[tr].std(0).clamp_min(1.e-5)
    u=(x-mu)/sd
    w=w/w[tr].mean()
    net=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=1.e-3)
    best=np.inf
    hist=[]
    for ep in range(18):
        opt.param_groups[0]['lr']=.009*(1-ep/18)
        for ix in tr[torch.randperm(len(tr))].split(1024):
            l=bce(net(u[ix]).ravel(),y[ix],weight=w[ix])
            opt.zero_grad(set_to_none=True);l.backward();opt.step()
        with torch.no_grad():
            logits=net(u[va]).ravel()
            metric=float(bce(logits,y[va],weight=w[va],reduction='sum')/w[va].sum())
            hist.append(metric)
            if metric>=best:continue
            best=metric
            W=net[0].weight.T/sd[:,None]
            bias=net[0].bias-mu@W
            out=net[2].weight[0]
            drift=float((logits-((x[va]@W+bias).relu()@out+net[2].bias[0])).abs().max())
            assert drift<1.e-3
            result=torch.cat([bias,W.flatten(),out,net[2].bias]).numpy().astype('<f4')
            cfg=dict(teacher=name,epoch=ep+1,ntrain=len(tr),nval=len(va),val_bce=best,mean_support=float(y[tr].mean()),drift=drift,
                    stop=b.j.digest((dest/'stop.bin').read_bytes()),sha256=b.j.digest(result))
    result.tofile(dest/'reliability.bin')
    (dest/'reliability.json').write_text(json.dumps(dict(cfg,curve=hist),indent=1))
    print('ok',cfg,flush=True)
if __name__=='__main__':train(sys.argv[1])
