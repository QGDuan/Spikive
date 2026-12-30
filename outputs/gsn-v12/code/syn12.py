"""Learn conditional transmission probabilities from one cloud.
A view is a repeat stimulus. A region that cannot reproduce its support in other exposures gets less responsibility."""
from fit12 import *
def train(sc,t,kinds):
    tag=sc+'_'+t
    fn=R/f'v12cue/{tag}.npz'
    for _ in range(600):
        if fn.is_file():break
        time.sleep(.5)
    start=time.time()
    with np.load(fn) as z:
        idx=z['idx'];F=gpu(z['F']);v=[gpu(z['v'+str(i)])for i in range(15)]
        q=[gpu(z['q'+str(i)]) for i in range(15)]
        A=[gpu(z[str(i)]).float()/255 for i in range(15)]
    n=torch.bincount(gpu(idx.astype('i8')),minlength=2048).float()
    # Estimate class-conditional reproducibility with no identities shared between views.
    agree=[torch.zeros(m.shape[1],device='cuda')for m in A]
    counted=[torch.zeros_like(m)for m in agree]
    for i,C in enumerate(A):
        for j in range(i):
            D=A[j]
            joint=v[i]*v[j]*n
            mw=joint@C; nw=joint@D
            hit=2*((C.T*joint[None]).half()@D.half()).float()
            sim=hit/(mw[:,None]+nw[None,:]).clamp_min(1e-5)
            agree[i]+=mw*sim.max(1).values
            counted[i]+=mw
            agree[j]+=nw*sim.max(0).values
            counted[j]+=nw
    scores=[]
    for a,x,vv,rec,cnt in zip(A,q,v,agree,counted):
        resp=rec/cnt.clamp_min(1e-6)
        prior=x[:,0].clip(.001)
        qual=prior**2 if t.startswith('sam') else (1+prior)/3
        hist=(a.T*(vv*n)[None])
        mu=(hist@F)/hist.sum(1,keepdim=True).clamp_min(1.e-6)
        strength=mu.norm(dim=1)
        consensus=normalize(F)@normalize(mu).T
        size=x[:,1].clamp_min(1.e-5)
        scores.append((resp,qual,strength,consensus,size))
    for kind in kinds:
        out=R/'learn'/kind;out.mkdir(exist_ok=True,parents=True)
        p=torch.zeros((2048,2048),device='cuda')
        den=torch.zeros_like(p)
        for a,vv,(resp,qual,strength,consensus,size)in zip(A,v,scores):
            # Matrix fit by a weighted conditional frequency under competing responses.
            evidence=(resp*qual).clamp_min(1.e-4)
            if kind=='assoc': gain=evidence**3*(1+strength)**2
            elif kind=='contrast':gain=evidence**3*(1+strength)**2/size**.5
            elif kind=='local':gain=evidence**2*(1+strength)**2/size
            elif kind=='bound':gain=evidence**3*(1+strength)**3/size**.33
            else:raise ValueError(kind)
            pri=a**2*gain[None,:]*torch.exp(2*(consensus-1))
            choice=pri/(pri.sum(1,keepdim=True).clamp_min(1e-9))
            act=(choice.half()@a.T.half()).float()
            cof=vv[:,None]*vv[None,:]
            conf=(choice@(evidence**2))[:,None]
            p+=cof*conf*act
            den+=cof*conf
        p=p/den.clamp_min(1.e-6);p.fill_diagonal_(1.)
        p[:,0]=p[0,:]=0
        W=np.rint(p.cpu().numpy().clip(0,1)*255).astype('u1')
        idx.tofile(out/f'{tag}.idx');W.tofile(out/f'{tag}.aff')
        stamp=json.loads((Z/f'ply/{sc}/{t}.json').read_text())
        (out/f'{tag}.json').write_text(json.dumps(dict(feature=stamp['feature_sha'],teacher=t,scene=sc,views=plan[sc]['train'],idx=sha(idx),W=sha(W),density=(W>0).mean())))
    print(tag,kinds,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.25)
    for t in ['dinov3','radio','sam1','sam2']:
        for sc in plan:train(sc,t,sys.argv[1:])
