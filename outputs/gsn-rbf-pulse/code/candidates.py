"""Create sparse contacts independent of queries. Existing FHGS features are read only."""
from field_rbf import *
from fit import Evidence
from ablate import adapt
RUN=OUT.parents[1]/'work/interactive'
CACHE=RUN/'rbf';CACHE.mkdir(parents=True,exist_ok=True)
def bridges(C,seed=104729):
    """One shuffled directed chain per visible proposal, per training camera.
    Unlike fixed remote landmarks these are accessible both as emitter and receiver."""
    out=[];gen=np.random.default_rng(seed)
    for q,code,bits,loc,c in C.tables:
        k=code[loc]
        ids=np.flatnonzero((q[k].astype('i4')*c)>=13770)
        gen.shuffle(ids)
        a=ids[np.argsort(k[ids],kind='stable')]
        b=np.roll(a,-1)
        ok=(k[a]==k[b])&(a!=b)
        out.append(a[ok]*C.n+b[ok])
    return np.concatenate(out)
def pair_evidence(C,s,t):
    v=lambda a:torch.as_tensor(np.array(a),device='cuda')
    tot=torch.zeros(s.shape,dtype=torch.int32,device='cuda')
    pos=torch.zeros_like(tot);obs=torch.zeros_like(tot)
    for q,code,bits,loc,c in C.tables:
        cf=v(c);k=v(code[loc].astype('i4'))[s]
        w=torch.minimum(cf[s],cf[t]).int()*v(q)[k]
        ix=k-1
        ok=((v(bits)[v(loc.astype('i4'))[t],ix>>3].int()>>(7-(ix&7)))&1)
        pos.add_(w*ok);tot.add_(w);obs.add_((w*ok)>=13770)
    return [pos/tot.clamp_min(1),tot/51000.,obs]
@torch.no_grad()
def compute(sc):
    start=time.perf_counter()
    ev=Evidence(RUN/'scenes'/sc/'data','ray')
    C=Context(sc);n=C.n
    p=ev.score('votes');th=adapt(ev,p)
    ids=ev.pre*n+ev.net.dst
    keep=(p>=.27)
    ids=ids[keep];pr=p[keep]
    u,b=np.unique(np.r_[ids,bridges(C)],return_index=True)
    local=np.where(b<len(ids),pr[b.clip(max=len(ids)-1)],-1).astype('f4')
    src,dst=(u//n).astype('i4'),(u%n).astype('i4')
    assert (src!=dst).all()
    v=lambda a:torch.as_tensor(a,device='cuda')
    s,t=v(src),v(dst)
    x=v(np.load(OLD/'models'/f'{sc}.npz')['xyz'])
    m=np.load(OUT/'models'/f'{sc}_field.npz')
    r=v(m['r'].ravel());c=v(m['c']).float();iso=v(m['iso']).float()
    tp,un=np.load(OUT/'metrics'/f'{sc}_holdout.npy')[:,1:3].astype('f4').T
    trust=tp/(un+2)
    def field(i,j):
        a=x[j]-x[i];Y=sh(unit(a),2)
        d=a.norm(dim=-1)/r[i]
        g=kernel(d);env=envelope(d)
        h=(((Y[:,None,:]*c[i]).sum(-1)*g).sum(1)*env).clamp(0,1)
        f=(iso[i]*g).sum(1)*env
        return [h,f,d.clamp(max=99.)]
    parts=[]
    for i,j in zip(s.split(524288),t.split(524288)):
        parts.append(torch.stack(field(i,j)+field(j,i)+pair_evidence(C,i,j)+pair_evidence(C,j,i)).cpu().numpy())
    z=dict(zip(('h','f','d','hr','fr','dr','q','mass','hits','qr','massr','hitsr'),np.concatenate(parts,1)))
    np.savez(CACHE/f'{sc}_edges.npz',src=src,dst=dst,theta=th,local=local,trust=trust,**z)
    return dict(scene=sc,n=n,contacts=len(src),local=len(ids),extra=(local<0).sum(),seconds=time.perf_counter()-start)
if __name__=='__main__':
    rows=[]
    for sc in sys.argv[1:] or SCENES:
        r=compute(sc);print(r,flush=True);rows.append(r)
        with (OUT/'metrics/contacts.csv').open('w') as f:
            w=csv.DictWriter(f,list(r));w.writeheader();w.writerows(rows)
