"""Train an independent directional matrix using region repeatability and
compatibility with each channel's graph neighborhood, conditioned on the
projection that can actually see that channel. No task labels are imported."""
from calibrate12 import *
def run(sc,t):
    tag=sc+'_'+t
    st=time.time()
    meta=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
    src=R/('triple' if t.startswith('sam') else 'v12cue')/(tag+'.npz')
    for _ in range(1200):
        if src.is_file():break
        time.sleep(.5)
    with np.load(src)as z:
        F=normalize(gpu(z['F'])); c=z['idx']; A=[gpu(z[str(i)]).float()/255 for i in range(15)]
        v=[gpu(z['v'+str(i)])for i in range(15)];q=[gpu(z['q'+str(i)])for i in range(15)]
    def read(kind):
        d=(heat if kind.startswith(('h','link')) else R/'learn')/kind
        stamp=json.loads((d/(tag+'.json')).read_text())
        assert stamp['feature']==meta['feature_sha'] and stamp['idx']==sha(c) and (stamp['teacher'],stamp['scene'])==(t,sc)
        a=np.fromfile(d/(tag+'.aff'),'u1').reshape(2048,2048)
        assert sha(a)==stamp['W']
        return gpu(a).float()/255
    cold,warm,old,mid,raw=map(read,['link24','hwide','vote','contrast','assoc'])
    n=torch.bincount(gpu(c.astype('i8')),minlength=2048).float()
    agree=[torch.zeros(m.shape[1],device='cuda')for m in A]
    counts=[torch.zeros_like(m)for m in agree]
    for i,x in enumerate(A):
        for j in range(i):
            y=A[j]
            joint=v[i]*v[j]*n
            mw=joint@x; nw=joint@y
            hit=2*((x.T*joint[None]).half()@y.half()).float()
            sim=hit/(mw[:,None]+nw[None,:]).clamp_min(1e-5)
            agree[i]+=mw*sim.max(1).values
            counts[i]+=mw
            agree[j]+=nw*sim.max(0).values
            counts[j]+=nw
    def mul(a,b):return (a.half()@b.half()).float()
    def overlap(x,y,mass):
        p=(x*mass[None]);q=mass@y
        return 2*mul(p,y)/(q[None]+p.sum(1,keepdim=True)).clamp_min(.0001)
    num=torch.zeros((4,2048,2048),device='cuda')
    den=torch.zeros_like(num)
    for a,x,vv,rec,cnt in zip(A,q,v,agree,counts):
        resp=rec/cnt.clamp_min(1.e-6)
        conf=x[:,0].clip(.001)
        quality=conf**2 if t.startswith('sam') else (1+conf)/3
        mass=vv*n
        hist=(a.T*mass[None])
        mu=(hist@F)/hist.sum(1,keepdim=True).clamp_min(1.e-6)
        coherence=mu.norm(dim=1)
        sim=F@normalize(mu).T
        size=x[:,1].clamp_min(1.e-5)
        certainty=(resp*quality).clamp_min(.0001)
        physical=torch.maximum(overlap(cold,a,mass),overlap(warm,a,mass))
        strength=(1+coherence).square()
        basis=a.square()*torch.exp(2*(sim-1))*strength[None]
        strength=certainty**3
        coverage=vv[:,None]*vv[None,:]
        for k,importance in enumerate([strength, strength/size.sqrt(), strength*physical.square(), strength**2*physical]):
            prob=basis*importance
            prob=prob/prob.sum(1,keepdim=True).clamp_min(1.e-15)
            expectation=mul(prob,a.T)
            reliability=coverage*(prob@certainty.square())[:,None]
            num[k].addcmul_(reliability,expectation)
            den[k]+=reliability
    B,P,G,Q=num/den.clamp_min(1.e-7)
    for key,M in {
        'response':(B+P+cold)/3,
        'agreement':(G+Q+mid+cold)/4,
        'explain':(B+P+G+Q+cold+old)/6,
        'consensus':(B+G+mid+old+cold+warm)/6,
        'plural':(raw+B+P+mid+G+Q)/6
    }.items():save(key,tag,c,M,meta,sc,t)
    print(tag,round(time.time()-st,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.12)
    for t in sys.argv[1:] or ('dinov3','radio','sam2','sam1'):
        for sc in plan:run(sc,t)
