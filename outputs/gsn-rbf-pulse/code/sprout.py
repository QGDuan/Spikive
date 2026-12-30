"""Sparse additional training contacts for neurons with poor strong out-degree.
Only training tables and frozen geometry are accessed, no seed list."""
from profiles import *
def grow(sc,z):
    start=time.perf_counter();C=Context(sc);n=C.n
    base=z.contextual()
    usable=np.bincount(z.src[base>=1],minlength=n)
    # Samples target receivers from uniform training proposals, including
    # those whose own winning proposal is not the same token.
    gen=np.random.default_rng(757)
    ss=[];tt=[]
    for q,code,bits,loc,c in C.tables:
        label=code[loc].astype('i4')
        ix=np.flatnonzero((q[label]*c.astype('i4')>=13770)&(usable<5))
        ii=ix[np.argsort(label[ix],kind='stable')]
        keys,group=np.unique(label[ii],return_index=True)
        for k,ids in zip(keys,np.split(ii,group[1:])):
            members=((bits[:,(k-1)>>3]>>(7-((k-1)&7)))&1)
            hits=np.flatnonzero((members[loc]>0)&(c>=128))
            if len(hits):
                ss.append(ids)
                tt.append(gen.choice(hits,len(ids)))
    src=np.concatenate(ss);dst=np.concatenate(tt)
    paths=np.unique(src[src!=dst]*n+dst[src!=dst])
    paths=np.setdiff1d(paths,z.src.astype('i8')*n+z.dst,assume_unique=True)
    s,t=paths//n,paths%n
    S,J=[torch.as_tensor(a,device='cuda') for a in [s,t]]
    q,mass,hits=[a.cpu().numpy() for a in pair_evidence(C,S,J)]
    v=lambda a:torch.as_tensor(a,dtype=torch.float32,device='cuda')
    x=v(np.load(OLD/'models'/f'{sc}.npz')['xyz'])
    model=np.load(OUT/'models'/f'{sc}_field.npz')
    vec=x[J]-x[S];Y=sh(unit(vec),2)
    d=vec.norm(dim=1)/v(model['r'].ravel())[S]
    h=(((Y[:,None,:]*v(model['c'])[S]).sum(-1)*kernel(d)).sum(1)*envelope(d)).clamp(0,1).cpu().numpy()
    beta=.44*z.trust[s];p=(q*mass+.25)/(mass+.5)
    post=p*(1-beta)+beta*h
    w=pulses(post+.10,z.theta[t])
    print(sc,len(paths),int((w>0).sum()),int((w>=1).sum()),time.perf_counter()-start,flush=True)
    np.savez(CACHE/f'{sc}_sprout.npz',s=s,t=t,q=q,mass=mass,h=h)
    return s,t,w
def attach(z,s,t,w,base,name):
    src=np.r_[z.src,s];dst=np.r_[z.dst,t];a=np.r_[base,w]
    order=np.argsort(src,kind='stable')
    return pack(OUT/'models'/f'{z.sc}_{name}.bin',z.n,src[order],dst[order],a[order],exact=True)
if __name__=='__main__':
    for sc in SCENES:
        z=Profiles(sc)
        s,t,w=grow(sc,z);a=z.contextual()
        attach(z,s,t,w,a,'boost')
        # Discard the weakest context contacts for a second cost-vs-coverage control.
        attach(z,s,t,w,np.where(z.local>=0,np.where(z.local>=.55,a,0.),a),'thin')
        # No extra table at inference. Weak bridges can enhance the pulse only with same-tick support.
        for name,key in [('eager','shape'),('steady','solid')]:
            b=z.local_w()
            if key=='solid':b=np.where(z.links(.7,.75),.54,b)
            attach(z,s,t,np.where(w>=1,.54,0),b,name)
        np.rint(z.trust*255).astype('u1').tofile(OUT/'models'/f'{sc}_trust.bin')
