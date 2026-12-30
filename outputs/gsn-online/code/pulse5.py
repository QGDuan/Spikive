"""Runtime for V5. The first three per-neuron bytes encode M, local B, relay B.
The default uses only learned path selection, not the V4 rule dispatcher."""
import ctypes as ct, functools,subprocess,tempfile,hashlib,json
import numpy as np
from temporal import Temporal, _sha
from stage5 import post,net,OUT,ROOT,path_for,pref
from route5 import Router

@functools.lru_cache(None)
def compiled():
    with tempfile.TemporaryDirectory() as temp:
        dst=temp+'/branch.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(ROOT/'pulse5.cpp'),'-o',dst],check=True)
        lib=ct.CDLL(dst)
        p,q,u=ct.c_void_p,ct.c_char_p,ct.c_uint32
        f=lib.branch
        f.argtypes=[p,q,p,u,u,u,u,p,p,p,p]
        f.restype=ct.c_uint64
        return f

class Pulse5:
    def __init__(self,arm,sc,reference=None,*,gate="fold"):
        self.d=d=reference or Temporal(sc,net(arm,sc),post(arm,sc))
        self.n=n=d.n;self.graph=d.graph;self.remote=d.remote;self.buf=d.buf
        self.stats=d.stats;self.trust=d.trust
        path=OUT/f'models/{pref(arm)}{sc}.bin'
        self.model=np.fromfile(path,np.uint8).reshape(3,n)
        meta=json.loads(path.with_suffix('.json').read_text())
        if meta['scene']!=sc or meta['sha256']!=_sha(self.model) or meta['n']!=n:raise ValueError('model mismatch')
        if not np.isin(self.model[0],[0,1,3]).all() or not np.isin(self.model[1:],[0,1,25,40,53,67,80]).all():raise ValueError('policy')
        from route5 import SharedRouter,Evidence
        if gate=="shared": self.router=SharedRouter(d)
        elif gate=="teacher": self.router=Evidence(d)
        elif gate=="fold": self.router=Router(sc,d)
        else: raise ValueError("unknown readout")
        self.ids=np.empty(n,'i4');self.ends=np.empty(n,'i4')
        self.bufstate=np.zeros((n,6),'u4')
        self.meta=np.zeros(12,'u4')
        self.info={}
        self.query=0
        self.exec=compiled()
        self.head=[(x.ctypes.data,self.buf,self.model.ctypes.data) for x in (self.graph,self.remote)]
        self.tail=[x.ctypes.data for x in (self.bufstate,self.ids,self.ends,self.meta)]
    def branch(self,seed,relay,bits=7):
        if seed==-1:
            self.info={}
            return np.empty(0,'i4'),np.empty(0,'i4'),0
        if not isinstance(seed,(int,np.integer)) or not 0<=seed<self.n:raise IndexError(seed)
        if self.query==4294967295:self.query=0;self.bufstate.fill(0)
        self.query+=1
        reads=self.exec(*self.head[int(relay)],int(seed),self.query,int(relay),bits,*self.tail)
        t=int(self.meta[0]);self.info=dict(zip(
          ('waves','second','first_n','delayed','blocked','checked','effective_views','first_admitted',
           'delayed_1','delayed_more','first_waves','different_relay'),map(int,self.meta)))
        return self.ids[:self.ends[t-1]].copy(),self.ends[:t].copy(),reads
    def click(self,seed,mode='joint'):
        if seed==-1:return self.branch(-1,False)
        if mode in ('unchanged','online','lag','veto','localstop'):
            x=self.d.click(seed,'same')
            return self.branch(seed,self.d.trace()['second'],dict(unchanged=0,online=7,lag=1,veto=6,localstop=2)[mode])
        if mode=='local':return self.branch(seed,False)
        if mode=='relay':return self.branch(seed,True)
        bits=dict(joint=7,route=0,joint_lag=1,joint_stop=6)[mode]
        local=self.branch(seed,False,bits);a=self.info
        remote=self.branch(seed,True,bits);b=self.info
        flag=self.router.choose(seed,local[0],remote[0])
        self.info=(b if flag else a)
        ids,ends,_=remote if flag else local
        return ids,ends,local[2]+remote[2]
    def trace(self):return self.info.copy()
