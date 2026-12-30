"""Joint gradients on production W14 causal prefixes. Only mask runs open target counts."""
from base import *
variant=sys.argv[1];assert variant in ('M','U','C')
guard(variant)
import torch as t,gc
from scipy.optimize import minimize
from scipy.special import expit
def gpu(x,dtype=t.float64):return t.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=dtype)
def ix(x):return gpu(x,t.int64)
def cpu(x):return x.detach().cpu().numpy()
def dot(x,y):return (x*y).sum(-1).clip(-1,1)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-30)
def train(s,out):
 start=time.monotonic();t.cuda.reset_peak_memory_stats()
 prior='M' if variant=='M'else'U'
 prefix=E/f'trace/{prior}/{s}'
 pre=E/('init' if prior=='U' else 'with-mask')/s
 z=read(prefix/'meta.json');wmeta=read(pre/'meta.json')
 assert z['stats']['K']==2048 and z['base']==hs(A/'worker29.js')
 x=inputdata(s);n=x['n'];assert n==z['n']==wmeta['n']
 c=np.fromfile(pre/'codes.u16','<u2').astype('i4')
 W0=np.fromfile(pre/'W.u8','u1').reshape(2048,2048)
 assert sha(c.astype('u2'))==wmeta['codes'] and sha(W0)==wmeta['W']
 def get(k,dtype,ncol):
    a=np.fromfile(prefix/k,dtype).reshape(-1,ncol)
    assert sha(a)==z['hs'][k];return a
 a=get('rows','f8',8);h=get('arrivals','i4',4);sources=get('sources','f8',11)
 q,j,num=a[:,:3].astype('i8').T
 origin=sources[:,0].astype('i8');assert origin.tolist()==z['starts']
 inputs0=N/f'fit/observed/{prior}/{s}.json'
 p=E/f'obs/{prior}/{s}.npy';assert hs(p)==read(inputs0)['sha']
 obs=np.load(p);valid=obs[:,1]>0;ys=obs[:,0]/obs[:,1].clip(min=1)
 def equal(mask):
    inv=mask/np.bincount(q,weights=mask,minlength=32)[q].clip(min=1)
    assert inv.sum()>0;return inv/inv.sum()
 sw=equal(valid);srcmask=None
 if variant!='U':
    m=E/f'with-mask/{s}/target.npz';srcmask=hs(m)
    assert read(m.with_suffix('.json'))['sha']==srcmask
    with np.load(m)as truth:
        assert np.array_equal(truth['seeds'],origin)
        den=truth['den'][q,j];ym=truth['yes'][q,j]/den.astype(float).clip(min=1)
    mw=equal(den>0)
    weights=.5*(sw+mw);positive=.5*(sw*ys+mw*ym)
 else:
    weights=sw;positive=sw*ys
 assert np.all((positive>=0)&(positive<=weights+1.e-10))
 weights,positive=gpu(weights),gpu(positive)
 seed=origin[q];f=x['f'].astype(float);A0=x['adj'];xyz=x['xyz'].astype(float)
 valid=(f*f).sum(1)>.5
 fs=f[seed];r=f[j];cs=dot(fs,r)
 mean=f[valid].mean(0);sq=np.square(f[valid]).mean(0)
 # Raw 32D W14 field has unit norm. Express its component distance contrast in units of 1/d.
 d=np.sqrt(32)*(sq-r*r+2*fs*(r-mean));di=gpu(d)
 median=z['stats']['threshold']
 curve=expit((cs-median)*4/max(.05,1-median))
 src=c[seed];dst=c[j];near=c[A0[j]]
 # q14 winner identity and rank-only volume offsets are fixed in this differentiable prefix.
 wins=sources[q,3:6].astype('i4')
 scores=sources[q,6:9].astype(float)
 adjust=(1-2*sources[q,2])*(1-2*sources[q,1])
 # W_ij changes trigger three differentiable paths: release, source vote, receiver retention.
 C=np.zeros((2048,32),'f8')
 for d0 in range(32):C[:,d0]=np.bincount(c,weights=f[:,d0],minlength=2048)
 C=unit(C);C[0]=0
 ii,jj=np.where((W0>0)&(W0<255));w=W0[ii,jj]/255.
 X=np.column_stack([np.ones_like(w),2*w-1,w-W0[jj,ii]/255.,dot(C[ii],C[jj])])
 base_log=np.log(w/(1-w));rawlog=gpu(base_log);features=gpu(X)
 lut=np.zeros(W0.shape,dtype='i8');lut[W0==255]=1;lut[ii,jj]=np.arange(len(w))+2
 constants=gpu([0,1])
 reverse=ix(lut[dst[:,None],near]);ret=ix(lut[near,dst[:,None]])
 cnt=gpu(2+(near>0).sum(1))
 ab=ix(lut[src[:,None],wins]);ba=ix(lut[wins,src[:,None]])
 v0=W0[src[:,None],wins]/255.*(W0[wins,src[:,None]]/255.)
 coef=gpu(scores/np.maximum(v0,1.e-50))
 ww=ix(lut[wins,dst[:,None]])
 direct=ix(lut[src,dst])
 same=gpu((src==dst)&(src!=0),t.bool)
 adjust=gpu(adjust);cur=gpu(curve)
 sender,age,rank,word=h.T;receiver=np.repeat(j,num)
 assert len(sender)==len(receiver) and word.min()>0
 nbr=A0[sender];axes=unit(xyz[nbr]-xyz[sender,None])
 vec=unit(xyz[receiver]-xyz[sender]);kernel=(1+dot(axes,vec[:,None]))**3
 kernel/=np.maximum(kernel.sum(1,keepdims=True),1e-25)
 angular=ix(lut[c[sender,None],c[nbr]])
 scos=.5*(1+dot(f[sender,None],f[nbr]))
 local0=np.maximum(W0[c[sender,None],c[nbr]]/255.,scos)
 angular0=np.sum(kernel*local0,1)
 # A full 4095 weight in the direct ranks, inherited reverse ranks or address ring is fixed.
 varying=word<4095
 assert np.max(abs(angular0[varying]-word[varying]/4095),initial=0.)<1./4095+1e-9
 ks=gpu(kernel*varying[:,None]);origin_sh=gpu(word/4095.-angular0*varying)
 s_cos=gpu(scos);amp=gpu(.5*(1+dot(f[sender],f[receiver])))
 age=gpu(age);narrow=ix(num);rows=ix(np.repeat(np.arange(len(j)),num))
 del axes,kernel,nbr,local0
 cs=gpu(cs)
 base=np.r_[x['weights'],np.zeros(4+32)]
 bias=gpu(base)
 # Lift each distinct gather to its own index once, so backwards has no hot shared sentinel for frozen zero arcs.
 seq=(ab,ba,ww,direct,reverse,ret,angular);size=[a.numel()for a in seq]
 flat=t.cat([i.reshape(-1)for i in seq])
 frozen=t.cat([constants,t.zeros(len(rawlog),device='cuda',dtype=t.float64)])[flat]
 allow=(flat>=2).double()
 rawlog=t.cat([t.zeros_like(constants),rawlog])[flat]
 features=t.cat([t.zeros((2,4),device='cuda',dtype=t.float64),features])[flat]
 def voltage(v):
    table=frozen+allow*t.sigmoid(rawlog+features@v[5:9])
    va,vb,vw,vd,vr,vt,vang=[p.view_as(i)for p,i in zip(table.split(size),seq)]
    vote=coef*va*vb
    total=vote.sum(1)
    post=t.where(same,1.,t.where(total>0,(vote*vw).sum(1)/total.clamp_min(1.e-50),vd))
    y=.75*post.square()/(post.square()+(1-post).square())+.25*cur
    p=y/(y+(1-y)*t.exp(-adjust*(2*post).clamp(max=1)))
    local=(1+(vr*vt).clamp_min(1.e-30).sqrt().sum(1))/cnt
    keep=v[4]*local/(v[4]*local+(1-v[4])*(1-local))
    sh=origin_sh+(ks*t.maximum(vang,s_cos)).sum(1)
    mass=t.segment_reduce((amp*sh)*keep[rows].pow(age),'sum',lengths=narrow,unsafe=True)
    threshold=v[0]+v[1]*(2*p-1)+v[2]*cs+di@v[9:]
    pot=threshold+v[3]*mass/(1+mass)
    return pot,p,keep,threshold
 # Count independent clicked sources, not the correlated events, for the quadratic penalty.
 ns=len(np.unique(q))
 def loss(v):
    logit=voltage(v)[0]
    return (t.nn.functional.softplus(logit)*weights-logit*positive).sum()+.5*(v-bias).square().sum()/ns
 def calc(v):
    ell=loss(v);g=t.autograd.grad(ell,v)[0]
    return t.cat([ell.detach().reshape(1),g])
 U,P,H,B0=map(cpu,voltage(bias))
 em=np.abs(P-a[:,4]).max();eh=np.abs(H-a[:,5]).max()
 mismatch=int(((U>=0)!=(a[:,6]>0)).sum())
 assert em<2e-6 and eh<2e-6 and mismatch<=1,(s,em,eh,mismatch)
 args=gpu(base).requires_grad_(True)
 stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
 with t.cuda.stream(stream):calc(args);calc(args)
 t.cuda.current_stream().wait_stream(stream)
 graph=t.cuda.CUDAGraph()
 with t.cuda.graph(graph,stream=stream):val=calc(args)
 def obj(v):
    with t.no_grad():args.copy_(t.from_numpy(v))
    graph.replay();res=cpu(val)
    return float(res[0]),res[1:]
 initial,g0=obj(base)
 axes=np.r_[np.eye(len(base))[:9],np.random.default_rng(101).standard_normal((3,len(base)))/np.sqrt(len(base))]
 err=max(abs((obj(base+t0*1.e-5)[0]-obj(base-t0*1.e-5)[0])/2.e-5-grad)for t0,grad in zip(axes,axes@g0))
 assert err<5e-5 and np.linalg.norm(g0[5:9])>0 and abs(g0[0])>0,(err,g0)
 bounds=[(None,None),(0,None),(0,None),(0,None),(.0001,.9999),(None,None),(-1,None)]+[(None,None)]*(len(base)-7)
 result=minimize(obj,base,method='L-BFGS-B',bounds=bounds,jac=True,options=dict(maxiter=320,maxls=50,gtol=1.e-8,ftol=1.e-12))
 assert result.success and result.fun<=initial+1.e-10,(s,result)
 v=result.x
 wnew=W0.copy()
 wnew[ii,jj]=np.rint(255*expit(base_log+X@v[5:9])).astype('u1')
 # Quantization and ranking are reapplied from scratch by the real worker for evaluation.
 u=cpu(voltage(gpu(v))[0])
 diff=np.abs(wnew.astype(int)-W0)
 outdata=E/f'fast/{variant}/{s}';outdata.mkdir(parents=True,exist_ok=True);wnew.tofile(outdata/'W.u8')
 beta=np.r_[np.sqrt(32)*v[9:],mean,sq]
 values=dict(scene=s,variant=variant,prior=prior,n=n,codes=wmeta['codes'],W=sha(wnew),W0=sha(W0),weights=v[:5].tolist(),read14=x['read14'],beta01=beta.tolist(),wcal=v[5:9].tolist(),wfeature_sha=sha(x['f']),
    ref=x['weights'],labels=srcmask,history=z['hs'],n_sources=ns,n_prefix=len(q),n_events=len(age),start=initial,loss=result.fun,steps=int(result.nit),grad_error=err,gradW=float(np.linalg.norm(g0[5:9])),gradB=g0[0],gradbeta=float(np.linalg.norm(g0[9:])),
    verification=dict(current=em,keep=eh,fire=mismatch),mean_start=float((U>=0).mean()),mean_end=float((u>=0).mean()),changed=int((diff>0).sum()),mean_delta=diff.sum()/max(len(ii),1)/255.,ms=round((time.monotonic()-start)*1000),MiB=round(t.cuda.max_memory_reserved()/2**20))
 assert values['changed']>0
 save(out,values)
 print(variant,s,round(initial,4),round(result.fun,4),values['changed'],np.round(v[:5],3),round(values['mean_start'],3),round(values['mean_end'],3),values['ms'],flush=True)
if __name__=='__main__':
 t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.cuda.set_per_process_memory_fraction(.255)
 for s in sys.argv[2:] or scenes:
    p=N/f'fast/{variant}/{s}.json'
    if not p.exists():train(s,p)
    gc.collect();t.cuda.empty_cache()
