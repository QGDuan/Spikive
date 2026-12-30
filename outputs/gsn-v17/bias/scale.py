"""Reliability attenuation of held-out excitation. Input statistics only from fit_bias."""
from fit_bias import *
def transform(sc,t,names,targets,source):
    tic=time.monotonic()
    tag=c.job(sc,t)
    z,m,u,v,w,proof=own(sc,t)
    src=B/source/tag
    srcinfo=c.meta(src)
    assert srcinfo['source']==proof
    with np.load(src.with_suffix('.npz'))as f: table=f['statistics']
    assert c.sha(table)==srcinfo['statistics']
    k=srcinfo['bins']
    y,b,p,q,v2,w2=table
    t0=table.reshape(6,k,k).sum(1)
    pos,neg=t0[:2]
    L=odds(pos,neg)
    marginal=L-odds(pos.sum(),neg.sum())
    a=u.mean(0);vv=v.mean(0)
    h=similarity(a,m)
    hh=groups(h,k)
    llr=c.tensor(marginal)[hh]
    learned=c.tensor(L)[hh].sigmoid()
    area=vv@m
    scale=c.rank(area,m)[:,None]
    _,x=c.ply(c.V14(sc,t))
    f=torch.nn.functional.normalize(c.tensor(x[:,61:93].copy()))
    center=c.tensor(c.incidence(z).T@f.cpu().numpy())/m[:,None].clamp_min(1)
    center[0]=0
    peer=((a*m)@center)/(a@m)[:,None].clamp_min(1e-8)
    d=c.rank(1-(peer*center).sum(1),m)[:,None]
    assert c.sha(d.cpu().numpy())==proof['het']
    amb=(1.-area/(a@m).clamp_min(1e-8)).clamp(0,1)[:,None]
    local=((vv-a.square())/(a*(1-a)).clamp_min(1e-8)).clamp(0,1)
    risk=d*(1-scale)
    seen=(a>0)&(m[:,None]*m>0)
    seen.fill_diagonal_(False)
    def sharpen(x):return x.square()/(x.square()+(1-x).square())
    def voltage(e):
        return 1.5*proof['src'][0]['weights'][1]*(sharpen(a+e*(learned-a))-sharpen(a))
    for name,target in zip(names,targets):
        if target=='narrow':change=risk*llr
        elif target=='asymmetric':change=d*((1-scale)*llr.relu()-scale*(-llr).relu())
        elif target=='confidence':change=amb*risk*llr
        elif target=='variance':change=local*llr
        elif target=='mixture':change=voltage(local)
        elif target=='correction':change=voltage(risk)
        elif target=='dispersion':change=voltage(d*amb)
        elif target=='cosupport':change=voltage(amb*risk)
        elif target=='surface':change=(1-scale)*llr
        elif target=='asymfull':change=(1-scale)*llr.relu()-scale*(-llr).relu()
        else:raise KeyError(target)
        payload=torch.where(seen,change*32,0.).round().clamp(-128,127).to(torch.int8)
        assert not payload.diagonal().any() and not payload[0].any() and not payload[:,0].any()
        payload=payload.cpu().numpy()
        dst=B/name/tag;dst.parent.mkdir(exist_ok=True,parents=True)
        with dst.with_suffix('.part').open('wb')as f:np.savez_compressed(f,bias17=payload,statistics=table)
        dst.with_suffix('.part').replace(dst.with_suffix('.npz'))
        out=dict(srcinfo,target=target,positive=int((payload>0).sum()),negative=int((payload<0).sum()),
          delta=c.sha(payload),model=c.sha(dst.with_suffix('.npz').read_bytes()),source_fit=srcinfo['target'],
          elapsed_transform=time.monotonic()-tic,peak_transform_MiB=torch.cuda.max_memory_allocated()/2**20)
        dst.with_suffix('.tmp').write_text(json.dumps(out,indent=1));dst.with_suffix('.tmp').replace(dst.with_suffix('.json'))
    print(tag,round(time.monotonic()-tic,3),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('targets',nargs='+')
    p.add_argument('--source',default='B06')
    p.add_argument('--scenes',nargs='+',choices=c.SCENES,default=c.SCENES)
    p.add_argument('--teachers',nargs='+',choices=c.FIELDS,default=c.FIELDS)
    args=p.parse_args()
    names,targets=zip(*(x.split('=')for x in args.targets))
    assert all(n.isalnum() and n.startswith('B') for n in names)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(2300*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.no_grad():
        for sc in args.scenes:
            for t in args.teachers:transform(sc,t,names,targets,args.source)
