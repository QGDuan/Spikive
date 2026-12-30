"""Training and development diagnostics, no evaluation labels or V30 query seeds."""
from learn30 import *
@t.inference_mode()
def dev(s,folder):
    e=scene(s);M=read(U/f'data/{s}.json');assert M['source']==e.lock
    i,wide,null,sd,link=pair(e);dest=cpu(e.g)
    R=spectrum(e);mu,sig=reg(e,R)
    weights={}
    for name,m in M['models'].items():weights[name]=field(e,link,m['parameters']['edge'])
    out={}
    for seed in read(V35/'seeds.json')[s]:
        a,_=prompt(e,i,seed)
        spread=samples(e,R,gpu([seed]))[0]
        c=.5*(wide[seed]+null+sd)
        z=(spread-mu)/sig
        u=z[1:5].mean()*sd
        adv={'Joint':('Joint',u),'Tied':('Tied',u),'NoScale':('NoScale',u),'ScaleOnly':('ScaleOnly',u),
             'Half':('Joint',u*.5),'NoContext':('Joint',0.),'Root':('Tied',(spread[1:5]-mu[1:5]).mean()-.25*(wide[seed]-wide.mean())),
             'Raw':('Joint',(spread[1:5]-mu[1:5]).mean()),'Far':('Joint',z[3:5].mean()*sd),
             'Local':('Joint',z[:3].mean()*sd),'Robust':('Joint',z[1:5].median()*sd),
             'NoScaleZ':('NoScale',u),'Null':('Joint',u),'Classical':('NoScale',u),
             'HalfCut':('Joint',.5*u),'Evidence':('Joint',u)}
        for k,(mode,shift)in adv.items():
            m=M['models'][mode]
            b,p,g,rho,w,h,tau=[m['parameters'][q]for q in KEYS]
            r=(null+sd) if k=='Null' else c
            if k in ('NoScaleZ','Classical'):tau=p
            if k in ('Classical','HalfCut'):r+=.25*(wide[seed]-wide.mean())
            if k=='Evidence':r-=.25*sd
            bias=b+p*(a-r)+tau*shift
            bias[e.f==0]=-1000.
            bits,st=replay(seed,dest,16,weights[mode],cpu(bias),cpu(t.sigmoid(h*a)),g,rho)
            out.setdefault(k,[]).append(np.packbits(bits))
    np.savez_compressed(folder/f'{s}.npz',**{k:np.stack(v)for k,v in out.items()})
    print(s,flush=True)
if __name__=='__main__':
    gpu_setup()
    folder=U/'dev/v30';folder.mkdir(parents=True,exist_ok=True)
    for s in SCENES:dev(s,folder);t.cuda.empty_cache()

