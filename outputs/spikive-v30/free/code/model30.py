"""V30. Per-scene learned coefficients on unchanged image-encoder V43 observations.
No W14 decoder, prompting engine, labels, segmentation, or cross-teacher substitution.
"""
from learn30 import *
import ctypes as ct
from collections import OrderedDict
p=ct.c_void_p;ii=ct.c_int
lib=ct.CDLL(str(U/'code/event30.so'))
solve=lib.solve30
solve.argtypes=3*[ii]+4*[p]+2*[ct.c_float]+6*[p];solve.restype=ii
def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data
def now():return time.perf_counter_ns()*1e-6
def send(seed,k,dst,weights,bias,emit,G,rho):
    n=len(dst);arr=np.empty
    assert dst.shape==weights.shape==(n,16)and dst.dtype==np.int32
    assert all(x.dtype==np.float32 for x in (weights,bias,emit))and len(bias)==len(emit)==n and 0<=seed<n
    ids=arr(n,np.int32);ticks=arr(n,np.int32);needs=arr(n,np.uint8)
    st=arr(2,np.int32);seen=np.zeros(n,np.uint8);blocked=seen.copy()
    start=now()
    size=solve(n,k,seed,*map(ptr,(dst,weights,bias,emit)),G,rho,*map(ptr,(ids,ticks,needs,st,seen,blocked)))
    elapsed=now()-start
    assert 1<=size<=n and ids[0]==seed
    return dict(ids=ids[:size].copy(),ticks=ticks[:size].copy(),needs=needs[:size].copy(),seen=seen,block=blocked,
                updates=int(st[1]),events=int(st[0]),propagate_ms=elapsed)
MODES=('V30','Instant','Short')
class Field:
    @t.inference_mode()
    def __init__(self,s):
        m=read(U/'data'/f'{s}.json')
        e=self.e=scene(s)
        if m['source']!=e.lock:raise RuntimeError('Feature or geometry fingerprint mismatch')
        self.s=s;self.n=e.n
        self.models={k:d['parameters']for k,d in m['models'].items()}
        self.i,self.wide,self.null,self.sd,self.link=pair(e)
        self.pop=self.wide[e.f>0].mean()
        self.R=spectrum(e);self.mu,self.sig=reg(e,self.R)
        self.dst=cpu(e.g);self.x=cpu(e.x)
        self.weights={}
        self.base='Tied'
        self.prepare(self.base)
        t.cuda.synchronize()
    def prepare(self,k):
        if k not in self.weights:self.weights[k]=field(self.e,self.link,self.models[k]['edge'])
        return self.weights[k]
    def recipe(self,mode):
        k={'NoScale':'NoScale','FreeScale':'Joint','NoGain':'ScaleOnly','Old':'Old'}.get(mode,self.base)
        m=self.models[k]
        return k,m,12 if mode=='Short'else 16,0. if mode=='Instant'else m['rho']
    @t.inference_mode()
    def one(self,seed,mode='V30',detail=False,check=False):
        e=self.e;k,m,nedge,rho=self.recipe(mode)
        weights=self.prepare(k)
        a,_=prompt(e,self.i,seed)
        spread=samples(e,self.R,self.i[seed:seed+1])[0]
        scale_z=((spread-self.mu)/self.sig.clamp_min(1e-6))[1:5].mean()
        z=scale_z*self.sd
        r=.5*(self.wide[seed]+self.null+self.sd)
        if mode=='Old':
            bias=m['b']+m['pair']*(a-r)+m['seed']*a
        else:
            if mode!="NoCenter":r=r+.25*(self.wide[seed]-self.pop)
            bias=m['b']+m['pair']*(a-r)+m['context']*z
        bias[e.f==0]=-1000
        b=cpu(bias);amp=cpu(t.sigmoid(m['emit']*a))
        out=send(seed,nedge,self.dst,weights,b,amp,m['G'],rho)
        if check:
            bits,st=replay(seed,self.dst,nedge,weights,b,amp,m['G'],rho,False)
            assert len(out['ids'])==bits.sum()and bits[out['ids']].all()
            assert int(out['needs'].sum())==st['history']
        out.update(rho=float(rho),release=float(amp[seed]),scale_z=float(scale_z)if e.f[seed]else 0.,observed=bool(e.f[seed]))
        return out
    def fan(self,origin,mode,release):
        key,m,k,_=self.recipe(mode);ids=self.dst[origin]
        vec=self.x[ids].astype('f8')-self.x[origin]
        vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1.e-12)
        vals=cpu(t.sigmoid(m['edge']*self.link[origin])).astype('f8')
        syn=self.weights[key][origin].astype('f8')
        kernel=(1.+np.clip(vec@vec.T,-1,1))**3
        assert np.max(abs(kernel@vals/kernel.sum(1)-syn))<1.e-5
        syn[k:]=0
        return dict(origin=int(origin),targets=ids.tolist(),axes=vec.tolist(),strengths=vals.tolist(),weights=syn.tolist(),
                    effective=(syn*release).tolist(),order=3,total_out=k,extra_out=k-12)
    @t.inference_mode()
    def multi(self,pts,mode):
        # Every source has its own potential state. Prompt conflicts are decided in spike time.
        start=now();n=self.n
        positive=[z for z,l in pts if l]
        last=positive[-1]
        high=np.iinfo(np.int32).max
        pos=np.full(n,high,np.int32);neg=pos.copy();need=np.zeros(n,np.uint8)
        seen=np.zeros(n,np.uint8);block=seen.copy()
        events=updates=0;prop=0.
        for seed,label in pts:
            out=self.one(seed,mode);ids,tt=out['ids'],out['ticks']
            if seed==last:summary=out
            if label:
                faster=tt<pos[ids];same=tt==pos[ids]
                need[ids[faster]]=out['needs'][faster];need[ids[same]]&=out['needs'][same]
                pos[ids]=np.minimum(pos[ids],tt)
            else:neg[ids]=np.minimum(neg[ids],tt)
            seen|=out['seen'];block|=out['block'];events+=out['events'];updates+=out['updates'];prop+=out['propagate_ms']
        if len(pts)==1:
            ids=summary['ids'];ticks=summary['ticks']
        else:
            fired=np.flatnonzero((pos<neg)&(pos>0))
            ids=np.r_[np.asarray(positive,dtype='i4'),fired[np.argsort(pos[fired],kind='stable')]].astype('i4')
            ticks=pos[ids]
        waves=np.bincount(ticks).cumsum().tolist()
        n=len(ids);cross=int(need[ids].sum());rho=summary['rho']
        ms=now()-start
        syn=self.fan(last,mode,summary['release'])
        result=dict(ids=ids.tolist(),sha=sha(ids),waves=waves,ms=ms,propagate_ms=prop,
                    observed=summary['observed'],scale=float(np.exp(summary['scale_z'])),scale_z=summary['scale_z'],
                    synapse=syn,rho=rho,retention=dict(updates=updates,low=rho,mean=rho,high=rho),fired=n,
                    same=n-len(positive)-cross,cross=cross,events=events,touched=int(seen.sum()),block=int(block.sum()))
        result['service_ms']=now()-start
        return result

