"""Gauge the single-click competition using geometry and per-exposure scalar responses."""
from learn30 import *
@t.inference_mode()
def dev(s,folder):
    e=scene(s);M=read(U/f'data/{s}.json');assert M['source']==e.lock
    i,wide,null,sd,link=pair(e);dest=cpu(e.g)
    R=spectrum(e);mu,sig=reg(e,R)
    weights={}
    for name,m in M['models'].items():weights[name]=field(e,link,m['parameters']['edge'])
    out={}
    val=wide[e.f>0].mean()
    for seed in read(V35/'seeds.json')[s]:
        a,_=prompt(e,i,seed)
        spread=samples(e,R,gpu([seed]))[0]
        c=.5*(wide[seed]+null+sd)
        z=(spread-mu)/sig
        u=z[1:5].mean()*sd
        delta=wide[seed]-val
        centered=c+.25*delta
        # Same matched-sign unlabelled feature competition. Additional diversity from same-view spread.
        use=e.obs[seed]>=0
        n=max(1,int(use.sum()))
        rr=R[e.obs[seed,use]]
        avg=rr.mean(0) if len(rr)else mu
        raw=((avg-mu)/sig)[1:5].mean()
        lo=u-.25*delta
        med=sd*((rr.median(0).values-mu)/sig)[1:5].mean()if len(rr)else u
        variants={'Tied':('Tied',u,c),'Joint':('Joint',u,c),
                  'C':('Tied',u,centered),'CJ':('Joint',u,centered),
                  'D':('Tied',u,c+.5*delta),'DJ':('Joint',u,c+.5*delta),
                  'Median':('Tied',med,centered),'Half':('Tied',u*.5,centered),
                  'Wide':('Tied',u,c-.25*delta),'Sum':('Tied',u,centered-.25*sd),
                  'Safe':('Tied',u*n/(n+1),centered),'Equal':('Tied',u,centered+(spread[-2]-mu[-2])),
                  'FN':('Tied',z[3:5].mean()*sd,centered),
                  'FNJoint':('Joint',z[3:5].mean()*sd,centered),
                  'CL':('Tied',u,centered+.25*sd),'Bal':('Tied',u*.75,centered),
                  'NonLocal':('Tied',u,c+spread[-2]-mu[-2]),
                  'Diff':('Tied',u,c+.5*(z[1]-z[4])*sd)}
        for k,(mode,shift,r)in variants.items():
            m=M['models'][mode];b,p,g,rho,w,h,tau=[m['parameters'][q]for q in KEYS]
            bias=b+p*(a-r)+tau*shift
            bias[e.f==0]=-1000.
            bits,st=replay(seed,dest,16,weights[mode],cpu(bias),cpu(t.sigmoid(h*a)),g,rho)
            out.setdefault(k,[]).append(np.packbits(bits))
    np.savez_compressed(folder/f'{s}.npz',**{k:np.stack(v)for k,v in out.items()})
    print(s,flush=True)
if __name__=='__main__':
    gpu_setup()
    folder=U/'dev/ref';folder.mkdir(parents=True,exist_ok=True)
    for s in SCENES:dev(s,folder);t.cuda.empty_cache()

