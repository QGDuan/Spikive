"""Estimate a compact directed W from registered measurements at four physical samplings.
The fourth measurement uses the new V16 geometry and a fresh independent fit for this teacher.
Each family has unit measure, split among its children equally.
No test cameras, held-out masks, segmentation answers or other branches are inputs.
"""
from fit16 import *
def rank(a,m):
    ix=torch.argsort(a,stable=True);v=m[ix]
    out=torch.zeros_like(m);out[ix]=(torch.cumsum(v,0)-v*.5)/v.sum()
    return out
def align(a,m):
    w=a*m.sqrt()
    p=torch.nn.functional.normalize(w)
    return (p@p.T).clamp(0,1)
def fourth(s,t,src):
    tag=job(s,t);model=Z/'train/models'/tag
    info=meta(model);pth=LIVE/f'{s}/{t}.ply';r=meta(pth)
    assert info['geometry']==r['geometry_sha'] and info['feature']==r['feature_sha']
    assert (info['weights']['scene'],info['weights']['teacher'])==(s,t)
    p=np.load(pth.with_suffix('.parent.npy'));n=p.max()+1
    assert np.array_equal(p[:n],np.arange(n)) and np.max(np.bincount(p))==2
    with np.load(model.with_suffix('.npz'))as d:
        c=d['codes'];w=d['gain'].reshape(K,K)
    assert sha(w)==info['weights']['W'] and sha(c)==info['weights']['idx']
    # Uniform fractional incidence. The weak child cannot double a contact.
    mass=1./np.bincount(p)[p]
    h=sparse.csr_matrix((mass.astype('f'),(p,c)),shape=(n,K))
    assert np.allclose(h.sum(axis=1),1)
    src.append(dict(feature=info['feature'],idx=sha(c),W=sha(w)))
    return h,w
def samples(s,t,cs,w,src,orig=False):
    tag=job(s,t)
    if orig:z=cs[0].copy()
    else:
        f=Z/f'learn/models/{tag}.npz'
        if not f.is_file():f=RAM/f'learn/mean/{tag}.npz'
        z=np.load(f)['codes']
    assert np.array_equal(z==0,cs[0]==0)
    B=[incidence(cs[0]),incidence(cs[1]),(incidence(cs[2])+incidence(cs[3]))*.5]
    h,g=fourth(s,t,src);B.append(h)
    C=incidence(z)
    m=tensor(np.asarray(C.sum(0)).ravel());m[0]=0
    U=[];V=[]
    for v,r in zip(B,[*w,g]):
        A=tensor((C.T@v).toarray());A[0,:]=0;A[:,0]=0
        A/=A.sum(1,keepdim=True).clamp_min(1e-7)
        base=tensor(r)/255
        U.append(A@base@A.T);V.append(A@base.square()@A.T)
    return z,m,torch.stack(U),torch.stack(V)
def fit(s,t,names,orig=False):
    tag=job(s,t);cs,w,src=inputs(s,t)
    z,m,U,V=samples(s,t,cs,w,src,orig)
    a=U.mean(0);v=V.mean(0)
    _,x=ply(V14(s,t));f=tensor(x[:,61:93].copy());f=torch.nn.functional.normalize(f)
    c=tensor(incidence(z).T@f.cpu().numpy())/m[:,None].clamp_min(1);c[0]=0
    # Expected size, within-contact feature dispersion, loss from quantization.
    expected=(a@m).clamp_min(1e-8)
    area=v@m
    group=rank(area,m)[:,None]
    peer=((a*m)@c)/expected[:,None]
    hetero=rank(1.-(peer*c).sum(1),m)[:,None]
    uncertainty=(1-area/expected).clamp(0,1)[:,None]
    spread=(1.-(a.square()@m)/area.clamp_min(1e-6)).clamp(0,1)[:,None]
    h=(align(a,m)*align(a.T,m)).sqrt()
    off=a.clone();off.fill_diagonal_(0)
    agreement=(align(off,m)*align(off.T,m)).sqrt()
    # Hold out the self-contact when estimating a missing boundary.
    rescue=uncertainty*(1-group)
    fallback=hetero*rescue*(agreement-a)
    # The baseline of the first variation is its own observed distribution.
    g=(a*(1.-a)).clamp_min(0)
    local=((g*h)@m)/(g@m).clamp_min(1e-9)
    log=dict(scene=s,teacher=t,idx=sha(z),src=src,counts=int(len(z)),active=int((m>0).sum()),
        contacts=sha(U.cpu().numpy()),energy=sha(V.cpu().numpy()),het=sha(hetero.cpu().numpy()))
    for name in names:
        if name=='rescue':y=a+fallback
        elif name=='couple':y=a+rescue*(hetero*hetero.T).sqrt()*(agreement-a)
        elif name=='repair':y=a+rescue*hetero*g*(agreement-group)
        elif name=='balance':y=a+g*(h-group)*(hetero*hetero.T).sqrt()
        elif name=='channel':y=a+g*(h-group)*hetero.T
        elif name=='anchor':y=a+g*(h-group)*(1.-spread)*hetero
        elif name=='mean':y=a
        elif name=='pow':y=v.sqrt()
        elif name=='radius':y=a+g*(h-group)
        elif name=='spread':y=a+g*(h-group)*hetero
        elif name=='water':y=a+g*(h-local[:,None])
        elif name=='risk':y=a+g*(h-group)*uncertainty
        elif name=='shape':y=a+g*(h-(1.-hetero))
        elif name=='mutual':y=a+g*(h-1.+hetero*(1.-group))
        elif name=='diff':y=a+g*(h-group)*(1.-spread)
        elif name=='adapt':y=a+g*(h-group-(1-hetero)*(1-group))
        elif name=='part':y=a+g*(h-torch.sqrt(group*(1.-hetero)))
        elif name=='extent':y=a+g*(h-group*hetero-(1.-hetero)*local[:,None])
        elif name=='centre':y=a+g*hetero*(h-group)+(1.-hetero)*g*(h-local[:,None])
        elif name=='hetero':y=a+g*(h-group)*(hetero+hetero.T)*.5
        else:raise KeyError(name)
        y=(255*y.clamp(0,1)).round().byte().cpu().numpy()
        np.fill_diagonal(y,(m.cpu().numpy()>0).astype('u1')*255)
        y[:,0]=y[0,:]=0
        path=R/'contacts'/('old'if orig else name)/tag;path.parent.mkdir(parents=True,exist_ok=True)
        with path.with_suffix('.part').open('wb')as ff:np.savez_compressed(ff,codes=z,gain=y)
        path.with_suffix('.part').replace(path.with_suffix('.npz'))
        path.with_suffix('.json').write_text(json.dumps(dict(log,op=name,original_address=orig,W=sha(y)),indent=1))
def V14(s,t):return V/f'ply/{s}/{t}.ply'
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('variants',nargs='+');cli.add_argument('--old',action='store_true')
    cli.add_argument('--scenes',nargs='+',default=SCENES);args=cli.parse_args()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(1400*2**20/torch.cuda.get_device_properties(0).total_memory)
    tasks=[(s,t)for s in args.scenes for t in FIELDS]
    while tasks:
        for s,t in tasks.copy():
            if not (Z/f'train/models/{s}_{t}.json').is_file():continue
            fit(s,t,args.variants,args.old);tasks.remove((s,t));print('OK',s,t)
        if tasks:time.sleep(3)
