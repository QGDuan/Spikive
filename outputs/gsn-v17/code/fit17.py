"""Training only. Learn directed contacts and release from model-local observations."""
from data17 import *
import torch,time
K=2048
PULSE=RAM/'pulse'
def gpu(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def avg(x):return float(x.mean())
def readviews(sc,t,p,n):
    key=job(sc,t);info=meta(Z/'train/checks'/key)
    assert info['scene']==sc and info['teacher']==t
    assert info['feature']==meta(LIVE/sc/t)['feature_sha']
    assert sorted(info['views'])==cameras(sc)[4]
    a0=torch.zeros((3,K,K),device='cuda');a1=torch.zeros_like(a0);a2=torch.zeros_like(a0)
    # Fit conditional region attention only to the local frozen population.
    with np.load(PULSE/f'out/{key}.npz')as h:
        for i,v in enumerate(info['views']):
            m=gpu(h['m'+str(i)])
            o=h['a'+str(i)]
            assert sha(o)==info['train'][i]['response']
            A=gpu(o)/255;score=gpu(h['s'+str(i)])
            # Fuzzy cosine in population space. Similarity^2 = energy in the projected direction.
            asp=(p*m)@A
            cos=asp.square()/((p.square()@m)[:,None]*(A.square().T@m)[None,:]).clamp_min(1e-9)
            enc=A.square()*score[None,:]
            weight=enc*cos
            mean=weight/weight.sum(1,keepdim=True).clamp_min(1e-8)
            hit=mean@A.T
            visible=(m/n.clamp_min(1)).sqrt().clamp(0,1)
            confidence=(weight.sum(1)/enc.sum(1).clamp_min(1e-8)).sqrt()
            c=(visible*confidence)[:,None]*visible[None,:]
            a0[i%3]+=c
            a1[i%3]+=c*hit
            a2[i%3]+=c*(mean@A.square().T)
    return a0,a1,a2
def fitm(p,n,tables):
    # Separate positive and negative innovations. Cross-fit weights on held-out cameras,
    # with a different normal equation per sending neuron group, regularized by one mean row.
    C,Y,S=tables
    n0=C.sum(0);y=Y.sum(0);sq=S.sum(0)
    numer=torch.zeros((2,K),device='cuda');denom=torch.zeros_like(numer)
    mass=n.sqrt()
    for h in range(3):
        delta=((y-Y[h])-p*(n0-C[h]))/(1+n0-C[h])
        delta.fill_diagonal_(0)
        d=torch.stack((delta.clamp_min(0),delta.clamp_max(0)))
        numer+=((Y[h]-p*C[h])*d)@mass
        denom+=(C[h]*d.square())@mass
    coeff=((numer+numer.mean(1,keepdim=True))/(denom+denom.mean(1,keepdim=True)).clamp_min(1e-12)).clamp(0,1)
    delta=(y-p*n0)/(1+n0)
    move=delta.clamp_min(0)*coeff[0,:,None]+delta.clamp_max(0)*coeff[1,:,None]
    # A second moment measures competing scales of response, in [0,1].
    purity=1-(4*(y-sq)/(1+n0)).clamp(0,1)
    return move,purity,coeff,n0
def sharpen(x):return x.square()/(x.square()+(1-x).square())
def norm(x):return torch.nn.functional.normalize(x)
def train(sc,t,mode):
    key=job(sc,t)
    pkg=np.load(X/f'compact/spread/{key}.npz');c=pkg['codes'];w=pkg['gain']
    info=meta(Z/'train/checks'/key)
    assert sha(c)==info['address']
    path=R/f'trained/{key}.npz'
    p=gpu(w.reshape(K,K))/255
    m=gpu(np.bincount(c,minlength=K));m[0]=0
    weights=meta(R/'stage'/key)['weights']
    observed=readviews(sc,t,p,m)
    move,purity,coeff,n0=fitm(p,m,observed)
    del observed
    move[0]=0;move[:,0]=0;move.fill_diagonal_(0)
    # Include zero historical edges in the estimator. Leave unobserved pairs unchanged.
    new=(p+move).clamp(0,1)
    assert (new[0]==0).all()
    # A second estimator damps transitions across overlapping receptive fields.
    a=norm(p*m.sqrt());b=norm(p.T*m.sqrt())
    congr=((a@a.T)*(b@b.T)).clamp(0,1).sqrt()
    conservative=(move.clamp_min(0)*congr+move.clamp_max(0)*(1-congr))*purity
    safe=(p+conservative).clamp(0,1)
    def syn(x):return (x*255).round().byte().cpu().numpy()
    def signed(x):return (x*32).round().clamp(-127,127).to(torch.int8).cpu().numpy()
    # Express the predicted change as *available* current, not a spontaneous firing bias.
    def release(x):return 2*weights[1]*.75*(sharpen(x)-sharpen(p))
    output=dict(direct=syn(new),safe=syn(safe),release=signed(release(new)),consent=signed(release(safe)))
    for v in output.values():assert (v[0]==0).all() and (v[:,0]==0).all()
    rec=dict(scene=sc,teacher=t,codes=sha(c),W=sha(w),feature=info['feature'],geometry=info['geometry'],views=info['views'],g=weights[3],prior=weights[1],evidence=avg(n0),
             coefficients=coeff.cpu().numpy().tolist(),mean_coeff=coeff.mean(1).tolist(),changed=int((output['direct']!=w.reshape(K,K)).sum()),signed_hits=int((output['consent']>0).sum()),signed_stops=int((output['consent']<0).sum()),**{k:sha(v)for k,v in output.items()})
    (Z/f'train/models/{key}.json').write_text(json.dumps(rec))
    with path.with_suffix('.tmp').open('wb')as h:np.savez_compressed(h,**output)
    path.with_suffix('.tmp').replace(path)
    print(key,rec['mean_coeff'],rec['signed_hits'],rec['signed_stops'],rec['changed'],torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(1900*2**20/torch.cuda.get_device_properties(0).total_memory)
    (R/'trained').mkdir(exist_ok=True,parents=True)
    jobs=[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in SCENES]
    with torch.inference_mode():
        while jobs:
            for s,t in jobs.copy():
                if not (PULSE/f'out/{job(s,t)}.npz').exists():continue
                if not (R/f'trained/{job(s,t)}.npz').exists():train(s,t,'native')
                jobs.remove((s,t))
            time.sleep(1)
