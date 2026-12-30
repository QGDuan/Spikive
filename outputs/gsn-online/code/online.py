"""Learn local temporal and stopping decisions within FHGS optimization.
No evaluation masks, future graph, future camera poses or labels are inputs.
The temporary contact graph is a spatial approximation, not the final RBF graph.
"""
from pathlib import Path
import ctypes as ct, tempfile, subprocess, csv, json, struct, time, hashlib
import torch
import numpy as np
from train_extended import RUN,OUT as OLD
from compile_tokens import table
OUT=Path(__file__).resolve().parents[1]

def codec(sc,view):
    # Build once, for every pixel, retaining exactly the training token codec.
    with np.load(RUN/f'lab/{sc}/grid{view}.npz') as frame:
        a={k:frame[k] for k in ('pts','quality','masks','dims')}
    h=a['masks'].shape[2]
    y,x=np.indices((h,256))
    p=np.stack([(x+.5)*a['dims'][1]/256,(y+.5)*a['dims'][0]/h],-1).reshape(-1,2)
    n=len(p); data=table(a,p,np.ones(n,'f4'))
    codes=np.frombuffer(data,'<u2',n,len(data)-3*n).astype('i4')
    return data[:-3*n],torch.from_numpy(codes).cuda().view(h,256)

def project(X,D):
    # Depth/alpha are the most recent cached *training* renders only.
    (prefix,lut),P,depth,alpha=D
    h,w=depth.shape
    C=X@P[:3]+P[3];z=C[:,2];U=.5*(C[:,:2]/z[:,None].clamp_min(1.e-5)+1)
    u=U[:,0];v=U[:,1]
    seen=(u>=0)&(u<1)&(v>=0)&(v<1)&(z>.01)
    u=u.clamp(0,.999999);v=v.clamp(0,.999999)
    y=(v*h).long();x=(u*w).long()
    rel=(depth[y,x]-z).abs()/z.clamp_min(.01)
    weight=seen*alpha[y,x]*(1-10*rel).clamp_min(0)
    loc=lut[(v*lut.shape[0]).long(),(u*256).long()]
    return prefix,loc.to(torch.int16),weight.mul(255).clamp(0,255).round().byte()

def interleave(x):
    x=x&0x1fffff
    for shift,mask in [(32,0x1f00000000ffff),(16,0x1f0000ff0000ff),(8,0x100f00f00f00f00f),(4,0x10c30c30c30c30c3),(2,0x1249249249249249)]:
        x=(x|(x<<shift))&mask
    return x

def contacts(X,F,epoch):
    # Rotate Morton axis priority across epochs. Choose the closest 12 of
    # 32 candidates. Strong currents can fire alone, weaker ones need peers.
    n=len(X);k=min(12,n-1);q=min(16,(n-1)//2)
    uv=(X-X.amin(0))/(X.amax(0)-X.amin(0)).clamp_min(1.e-6)
    x,y,z=interleave((uv.roll(epoch%3,1)*2097151).long()).unbind(1)
    order=(x|(y<<1)|(z<<2)).argsort()
    base=torch.arange(n,device=X.device)
    inv=torch.empty_like(base);inv[order]=base
    delta=base[:q]+1;delta=torch.cat([-delta,delta])
    F=torch.nn.functional.normalize(F,dim=1)
    edges=[];counts=[]
    for i in base.split(32768):
        nb=order[(inv[i,None]+delta)%n]
        dist=(X[nb]-X[i,None]).square().sum(-1)
        v=nb.gather(1,dist.topk(k,dim=1,largest=False,sorted=False).indices)
        sim=(F[v]*F[i,None]).sum(-1)
        ok=sim>=.55
        w=torch.where(sim>=.75,1.,.375+.625*(sim-.55))
        packed=(v<<12)|(w*4095).round().long()
        edges.append(packed[ok].int());counts.append(ok.sum(1).int())
    row=torch.cat(counts).cumsum(0).int()
    return torch.cat((row.new_tensor([n,sum(map(len,edges)),0]),row,*edges)).cpu().numpy()

def learn_loss(H):
    # Piecewise constant, nonconvex gate, finite hypothesis class.
    # Exact ERM from decayed vote histograms, no surrogate gradients.
    # A unit of evidence for crossing or stopping relative to the prior is
    # required. Missing votes are not votes against a neuron.
    x=H.view(-1,3,7,2)
    yes=x[:,:,:,1]; no=x[:,:,:,0]
    delta=(yes-no).flip(2).cumsum(2).flip(2).cumsum(1)
    # Maximize (TP - FP), equivalent to minimizing FN + FP.
    # One pseudo-observation per change from the conservative initialization.
    penalty=H.new_tensor([0,1,1,1,1,1,1])[None,None,:]+H.new_tensor([0,1,2])[None,:,None]
    best=(delta-penalty).flatten(1).argmax(1)
    w=best//7
    # On relay, anchor at majority vote. Resolve ties in favour of it.
    r=delta[torch.arange(len(w),device=w.device),w,2:]+H.new_tensor([0,0,1,0,0])
    cuts=torch.tensor([0,1,25,40,53,67,80],device=w.device,dtype=torch.uint8)
    m=torch.tensor([0,1,3],device=w.device,dtype=torch.uint8)
    return torch.stack([m[w],cuts[best%7],cuts[2+r.argmax(1)]],1)

class Online:
    def __init__(self,tr,sc,start=0,period=200,probes=128,tag='',threads=1):
        if not 1<=threads<=32:raise ValueError('threads out of range')
        self.threads=threads
        self.tag=tag
        self.start=start;self.period=period;self.probes=probes
        self.sc=sc;self.g=g=tr.gaussians;self.tr=tr
        self.rng=np.random.default_rng(19437)
        self.frames={};self.grammar={};self.records=[]
        self.views=json.loads((OLD.parent/'gsn-lab/tokens/manifest.json').read_text())[sc]['views']
        self.hist=torch.zeros((len(g.get_xyz),42),device='cuda')
        self.param=learn_loss(self.hist)
        self.lineage=torch.arange(len(g.get_xyz),device='cuda')
        self.startfeature=g.get_semantic.detach().clone()
        self.last=0
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'update.so'
            kernel='episode_omp.cpp' if threads>1 else 'episode.cpp'
            flags=['-fopenmp'] if threads>1 else []
            subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',*flags,str(Path(__file__).with_name(kernel)),'-o',str(f)],check=True)
            self.lib=ct.CDLL(str(f));self.sim=self.lib.episodes if threads==1 else self.lib.episodes_omp
            p,u=ct.c_void_p,ct.c_uint32
            self.sim.argtypes=[p,ct.c_char_p,p,u,u,p,p]+([ct.c_int] if threads>1 else [])
            self.sim.restype=ct.c_int if threads>1 else None
        oldext=g._extend_livo_metadata;oldprune=g._prune_livo_metadata
        def extend(source_mask=None,repeat=1,count=0):
            assert source_mask is not None
            oldext(source_mask,repeat,count)
            # A split child keeps a fraction of the parent's evidence.
            append=self.hist[source_mask].repeat(repeat,1)/max(2,repeat)
            self.hist=torch.cat((self.hist,append))
            self.param=torch.cat((self.param,self.param[source_mask].repeat(repeat,1)))
            self.lineage=torch.cat((self.lineage,self.lineage[source_mask].repeat(repeat)))
        def prune(mask):
            oldprune(mask)
            self.hist=self.hist[mask];self.param=self.param[mask];self.lineage=self.lineage[mask]
        g._extend_livo_metadata=extend;g._prune_livo_metadata=prune
        loss=tr.loss_computer
        def observe(pkg,cam,t):
            self.observe(pkg,cam,t)
            return loss(pkg,cam,t)
        tr.loss_computer=observe

    @torch.no_grad()
    def observe(self,pkg,cam,t):
        k=int(cam.image_name)
        if k in self.views:
            if k not in self.grammar:self.grammar[k]=codec(self.sc,k)
            self.frames[k]=(self.grammar[k],cam.full_proj_transform[:,(0,1,3)].clone(),
                          pkg['surf_depth'][0].detach().clone(),pkg['rend_alpha'][0].detach().clone())
        tick=t-self.start
        if tick%self.period and t!=self.tr.iterations:return
        if len(self.frames)<4:return
        self.update(t)
    @torch.no_grad()
    def update(self,t):
        t0=time.perf_counter()
        g=self.g;X=g.get_xyz.detach();n=len(X)
        assert not g.get_semantic.requires_grad and n==len(self.hist)
        frames=[project(X,self.frames[k]) for k in self.views if k in self.frames]
        idx=torch.stack([z[1] for z in frames]).cpu().numpy()
        vis=torch.stack([z[2] for z in frames]).cpu().numpy()
        buf=b''.join([struct.pack('<II',n,len(frames))]+[item for k,(header,*_) in enumerate(frames) for item in (header,idx[k].tobytes(),vis[k].tobytes())])
        graph=contacts(X,g.get_semantic,len(self.records))
        seed=self.rng.choice(n,min(self.probes,n),replace=False).astype('u4')
        delta=np.zeros((n,42),'f4');stats=np.zeros(8,'u8')
        args=(graph.ctypes.data,buf,seed.ctypes.data,len(seed),8192,delta.ctypes.data,stats.ctypes.data)
        if self.threads>1:
            used=self.sim(*args,self.threads)
            if used<1:raise RuntimeError(f'probe engine error {used}')
        else:
            self.sim(*args);used=1
        assert int(delta.sum())==int(stats[5]+stats[6])
        self.hist.mul_(.90).add_(torch.from_numpy(delta).to(X.device))
        old=self.param;self.param=learn_loss(self.hist)
        self.last=t
        r=dict(scene=self.sc,step=t,n=n,views=len(frames),edges=int(graph[1]),
          supported=int((self.hist.sum(1)>0).sum()),changed=int((self.param!=old).any(1).sum()),
          m1=int((self.param[:,0]==1).sum()),m3=int((self.param[:,0]==3).sum()),
          stop=int((self.param[:,1]>0).sum()),relay_changed=int((self.param[:,2]!=53).sum()))
        r.update(zip(('probes','lag0','lag1','lag2','lag3','neg','pos','truncated'),map(int,stats)))
        r['elapsed']=time.perf_counter()-t0
        if self.threads>1:r['probe_threads']=used
        with (OUT/f'metrics/learn_{self.tag}{self.sc}.csv').open('a' if self.records else 'w') as fp:
            wr=csv.DictWriter(fp,list(r))
            if not self.records:wr.writeheader()
            wr.writerow(r)
        self.records.append(r)
    def save(self,path):
        assert self.last==self.tr.iterations and len(self.records)>1
        f=self.g.get_semantic
        equal=torch.equal(f.contiguous().view(torch.int32),self.startfeature[self.lineage].contiguous().view(torch.int32))
        assert equal and not f.requires_grad and f.grad is None and len(self.hist)==len(f)
        model=self.param.T.contiguous().cpu().numpy()
        model.tofile(path)
        count=lambda x:dict(zip(*[z.tolist() for z in np.unique(x,return_counts=True)]))
        meta=dict(scene=self.sc,n=len(f),updates=len(self.records),views=self.views,first=self.records[0]['step'],
              last=self.last,exact_inheritance=equal,unique_ancestors=len(self.lineage.unique()),
              supported=int((self.hist.sum(1)>0).sum()),window=count(model[0]),stop=count(model[1]),relay=count(model[2]),
              sha256=hashlib.sha256(model).hexdigest(),policy='V5.0')
        path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
        return meta
