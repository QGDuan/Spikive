"""Continuous response persistence at dyadic separations. No segmentation or object labels."""
from io30 import *
@t.inference_mode()
def spectrum(e):
    idx=t.arange(4096,device='cuda',dtype=t.int32)
    x=idx%64;y=idx//64
    angles=t.arange(16,device='cuda',dtype=t.float32)*np.pi/8.
    radii=t.tensor([1.,2.,4.,8.,16.,32.],device='cuda')[:,None]
    offsets=t.stack([radii*angles.cos(),radii*angles.sin()]).round().int()
    u=x[:,None,None]+offsets[0]
    v=y[:,None,None]+offsets[1]
    ok=(u>=0)&(v>=0)&(u<64)&(v<64)
    i=(v*64+u).clamp(0,4095)
    rows=[]
    for k in range(15):
        r=e.tab[k,idx[:,None,None],i]
        local=(r*ok).sum(-1)/ok.sum(-1).clamp_min(1)
        mu=e.tab[k].mean(-1)
        sd=e.tab[k].std(-1)
        rows.append(t.cat([local,mu[:,None],sd[:,None]],dim=1))
    return t.cat(rows,dim=0)
def samples(e,R,i,mask=ALL):
    ix=e.obs[i]
    use=(ix>=0)&((1<<t.arange(15,device='cuda')&mask)>0)
    return (R[ix]*use[...,None]).sum(1)/use.sum(1).clamp_min(1)[:,None]
def reg(e,R):
    return t.stack([R.reshape(-1,8).mean(0),R.reshape(-1,8).std(0)])
@t.inference_mode()
def dev(s):
    e=scene(s);R=spectrum(e)
    m=read(V35/f'metrics/bankfit/{s}_V43.json')
    from learn import names
    pars=m['training']['Joint']['parameters']
    b,p,f,g,rho,w,h=[pars[k]for k in names]
    i,wide,null,sd,link=pair(e)
    dest=cpu(e.g);weights=field(e,link,w)
    ref,std=reg(e,R)
    selected=read(V35/'seeds.json')[s];out={};logs=[]
    for seed in selected:
        a,_=prompt(e,i,seed)
        spread=samples(e,R,gpu([seed]))[0]
        c=.5*(wide[seed]+null+sd)
        z=(spread-ref)/std
        logs.append(dict(seed=seed,spectrum=cpu(spread).tolist(),dev=cpu(z).tolist(),c=float(c)))
        adv={'Base':0.,'NearZ':z[:3].mean()*sd,'FarZ':z[3:5].mean()*sd,'SpreadZ':z[1:5].mean()*sd,'Pair':z[2]*sd,
             'Small':z[1:5].mean()*sd*.5,'Half':(spread[1:5]-ref[1:5]).mean()*.5,
             'Tonic':(spread[1:5]-ref[1:5]).mean(),'Centered':(spread[1:5]-ref[1:5]).mean()-(spread[-2]-ref[-2]),
             'Large':(spread[1:5]-ref[1:5]).mean()*1.5,'Width':(spread[-1]-ref[-1])*2,
             'MeanNorm':(spread[1:5]-ref[1:5]).mean()-.5*(wide[seed]-wide.mean()),
             'Root':(spread[1:5]-ref[1:5]).mean()-.25*(wide[seed]-wide.mean()),
             'Local':(spread[:3]-ref[:3]).mean(),'Slow':(spread[2:4]-ref[2:4]).mean()}
        for name,shift in adv.items():
            bias=b+p*(a-c+shift)+f*a
            bias[e.f==0]=-1000.
            bits,st=replay(seed,dest,16,weights,cpu(bias),cpu(t.sigmoid(h*a)),g,rho)
            out.setdefault(name,[]).append(np.packbits(bits))
    folder=U/'dev/persist';folder.mkdir(parents=True,exist_ok=True)
    save(folder/f'{s}.json',dict(average=cpu(ref).tolist(),sd=cpu(std).tolist(),items=logs))
    np.savez_compressed(folder/f'{s}.npz',**{k:np.stack(v)for k,v in out.items()})
    print(s,flush=True)
if __name__=='__main__':
    gpu_setup()
    for s in SCENES:dev(s);t.cuda.empty_cache()
