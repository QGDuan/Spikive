"""Learn a compact W from one PLY's response to two graph heat processes.

The first uses only physical contacts and learns each cell's typical angular spread.
The second follows directional feature agreement. All impulses are unlabeled.
The optional "address" path only projects onto the *same model's* new V12 dictionary.
"""
from self12_diff import affinity,tmp
from pathlib import Path
import os,json,hashlib,sys,time,numpy as np,torch
from torch.nn.functional import normalize
root=Path(os.environ['R12'])
pub=root/'ply'
base=Path(os.environ.get('R12','/dev/shm/gsn12/root'))/'learn'
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def gpu(x):return torch.from_numpy(np.ascontiguousarray(x)).cuda()
def estimate(g,steps=24,probe=8):
    W0=affinity(g,0,1,.75,0)
    W=affinity(g,4,1,.75,2)
    F=gpu(g['F']);n=len(F)
    def matrix(W):
        x=gpu(W.astype("f4").toarray());x/=x.sum(1,keepdim=True).clamp_min_(1.e-8)
        x.diagonal().add_(1);x.mul_(.5)
        return x
    P0=matrix(W0)
    q=F
    for _ in range(probe):q=P0@q
    # Row-conditioned variance on physical contacts.
    spread=(1.-(q*F).sum(1)).clamp_min(1.e-3)
    spread=spread.clamp(min=.01*(1-float(g['T'])),max=5.*(1-float(g['T'])))
    del P0
    p=matrix(W).half()
    # W is reversible. For stimulus i we need (P^t e_i)_j, hence the transpose.
    assert steps in (16,24,32,48,64)
    for _ in range(3):p=p@p
    if steps in (24,48):p=(p@p)@p
    if steps in (16,32,64):p=p@p
    if steps in (32,48,64):p=p@p
    if steps==64:p=p@p
    hx=p.T.float()
    peak=hx.amax(1,keepdim=True)
    hx.div_(peak.clamp_min_(1.e-8)).clamp_(min=1.e-9).log_().mul_(-.5)
    del p
    energy=F@F.T
    energy.mul_(-1).add_(1).clamp_min_(0.).div_(spread[:,None])
    energy.add_(hx)
    del hx
    # A two-channel energy with a logistic transition around one unit per channel.
    heat=energy.sub_(2.).mul_(-2).sigmoid_()
    heat[0,:]=0;heat[:,0]=0;heat.fill_diagonal_(1.)
    heat[0,0]=0
    return heat
def compress(heat,g,n=2048):
    # Weighted clustering of normalized impulse response profiles.
    F=gpu(g['F']);l=len(F)
    assert l>=n
    rng=np.random.default_rng(3112)
    mass=gpu(g['mass']).clip(min=.001)
    R=gpu(rng.standard_normal((l,128),dtype='f4'))
    embedded=normalize((heat.half()@(R*mass.sqrt()[:,None]).half()).float())
    X=normalize(torch.cat([embedded,.5*F],1))
    C=X[gpu(rng.choice(np.arange(1,l),n-1,replace=False))]
    for _ in range(8):
        j=(X.half()@C.half().T).argmax(1)
        M=torch.zeros((n-1,l),device='cuda',dtype=torch.half)
        M[j,torch.arange(l,device='cuda')]=mass.half()
        M[:,0]=0
        C=normalize((M@X.half()).float())
    c=j.cpu().numpy().astype('u2')+1;c[0]=0
    return c[g['code']]
def project(heat,g,c,n=2048):
    l=len(g['F'])
    i=c.astype('i8')*l+g['code']
    U=gpu(np.bincount(i,minlength=n*l).reshape(n,l).astype('f4'))
    U[0]=0;U[:,0]=0
    U=U/U.sum(1,keepdim=True).clamp_min_(1.e-6)
    U=U.half()
    return ((U@heat.half())@U.T).float()
def output(kind,tag,c,P,info):
    path=tmp/kind;path.mkdir(exist_ok=True)
    p=path/tag
    P.fill_diagonal_(1)
    P[:,0]=0;P[0]=0
    W=np.rint(P.clamp(0.,1.).cpu().numpy()*255).astype('u1')
    assert c.dtype==np.uint16 and c.max()<len(W)
    c.tofile(p.with_suffix('.idx'));W.tofile(p.with_suffix('.aff'))
    p.with_suffix('.json').write_text(json.dumps(info|dict(kind=kind,idx=sha(c),W=sha(W),density=float((W>0).mean()))))
def run(sc,t,steps,probe,v='A_64'):
    tag=f'{sc}_{t}';src=tmp/f'{tag}_{v}.npz'
    tic=time.perf_counter()
    meta=json.loads((pub/sc/(t+'.json')).read_text())
    with np.load(src)as z:g={k:z[k]for k in z.files}
    n=int(g['N']);assert n==meta['n']
    info=dict(scene=sc,teacher=t,n=n,feature=meta['feature_sha'],geometry=meta['geometry_sha'],pool=sha(src.read_bytes()),steps=steps,probe=probe)
    heat=estimate(g,steps,probe)
    # Only W14's contrast-address projection is consumed. The independent
    # heat-only dictionary is neither a prerequisite nor used by W14 and
    # assumes at least 2048 graph cells (not met in four of these scenes).
    if os.environ.get('SELF12_PURE_ONLY')=='1':
        c=compress(heat,g)
        out=project(heat,g,c)
        output(f'heat{steps}',tag,c,out,info)
    ref=base/'contrast'/tag
    if os.environ.get('SELF12_PURE_ONLY')!='1':
        label=json.loads(ref.with_suffix('.json').read_text())
        assert label['teacher']==t and label['scene']==sc and label['feature']==info['feature']
        c=np.fromfile(ref.with_suffix('.idx'),'u2')
        assert sha(c)==label['idx'] and len(c)==n and c.max()<2048
        y=project(heat,g,c)
        output(f'link{steps}',tag,c,y,info)
    print(tag,steps,round(time.perf_counter()-tic,2),torch.cuda.max_memory_allocated()//2**20,torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(3600*2**20/torch.cuda.get_device_properties(0).total_memory)
    with torch.no_grad():
        for t in ('sam2',):
            for sc in os.environ['SEL_SC'].split():
                run(sc,t,int(sys.argv[1]),int(sys.argv[2]));torch.cuda.empty_cache()
