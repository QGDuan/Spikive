"""Diagnostic series. Competition against a reference integrated over radii, or a null radio pair."""
from cov import *
def response(e,info):
    v=info['fit']['parameters']
    b,pp,f,g,rho,w,h=[v[key]for key in names]
    i,mean,mat,link=common(e)
    raw=mat.clamp(-1,1);wide=raw[:,2:].mean(1)
    dst=cpu(e.g);weight=field(e,link,w)
    # Spatially decorrelated baseline, moving block average over independent physical probes.
    rng=np.random.default_rng(350285)
    global_pair=e.sim(i,gpu(rng.integers(0,e.n,size=(e.n,8),dtype=np.int32)),ALL)
    d=global_pair[global_pair>-2];null=d.mean();sd=d.std()
    print(e.s,'null',round(float(null),3),'std',round(float(sd),3),'contrast',t.quantile(wide,t.tensor([.1,.5,.9],device='cuda')).tolist(),flush=True)
    return i,mean,raw,wide,dst,weight,null,sd
def run(s):
    rows=[];outputs={};e=Contrast(s,'V43')
    m=read(L/f'metrics/covfit/{s}_V43.json')
    assert m['source']==e.lock
    v=m['fit']['parameters'];b,pp,f,g,rho,w,h=[v[key]for key in names]
    i,mean,raw,wide,dst,weight,null,sd=response(e,m)
    for q,seed in enumerate(read(L/'seeds.json')[s]):
        a,ms=prompt(e,i,seed)
        c=.5*(wide+wide[seed])
        amp=cpu(t.sigmoid(h*a))
        options=dict(Std=null+sd,HalfStd=null+.5*sd,DoubleStd=null+sd*2,Nominal=.25,NominalHigh=.375,
                     Chance=null,Half=(c+null)*.5,Reg=(c+null+sd)*.5,RootReg=.5*(wide[seed]+null+sd),
                     Inverted=null+2*sd-.5*c,Self=null+2*sd-.5*wide[seed],
                     RootSpan=wide[seed]*.5+null*.5,Robust=.5*(raw[:,2:].median(1).values+raw[seed,2:].median()),
                     Farthest=(raw[:,3:].mean(1)+raw[seed,3:].mean())*.5,Reciprocal=(wide*wide[seed]).relu().sqrt())
        for title,r in options.items():
            B=b+pp*(a-r)+f*a
            B[e.f==0]=-1000
            out,stat=replay(seed,dst,16,weight,cpu(B),amp,g,rho)
            outputs.setdefault(title,[]).append(np.packbits(out))
            rows.append(dict(scene=s,method=title,q=q,seed=seed,size=int(out.sum()),ms_prompt=ms,**stat))
    (L/'spread').mkdir(exist_ok=True)
    np.savez_compressed(L/f'spread/{s}.npz',**{k:np.stack(v)for k,v in outputs.items()})
    save(L/f'metrics/spreadspikes/{s}.json',rows)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.24)
    with t.inference_mode():
        for s in SCENES:run(s);t.cuda.empty_cache()
