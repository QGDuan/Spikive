"""SAM2 V43 single-seed, single-readout propagation. Immutable 3D addresses, no region targets."""
from pathlib import Path
import sys, time, json
U=Path(__file__).resolve().parents[1]
OLD=U.parents[1]/'spikive-v30/free'
sys.path.insert(0,str(OLD/'code'))
from source31 import scene
from io30 import geometry, random_pair, all_scenes, cpu,gpu,prompt,unit,projection,field,replay,sha,read,hd,save,np,t,A,H,ALL,SCENES,plan
from observed import valid_reference
from model30 import Field as SharedField, now, send
from persistence import spectrum,samples
MODES=('V31','Instant','Short')
KEYS=['b','pair','G','rho','edge','emit','context']
def setup():
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction((3950*2**20)/t.cuda.get_device_properties(0).total_memory)
    t.backends.cuda.matmul.allow_tf32=False
def retention(m,mode):
    return 0. if mode=='Instant'else m['rho']
def current(sim,center,scale,m):
    return m['b']+m['pair']*(sim-center)+m['context']*scale
def contact(center,sd,wide,pop):
    return .5*(wide+center+sd)+.25*(wide-pop)
def statistics(e):
    R=spectrum(e)
    extra=[]
    for tab in e.tab:
        y=tab.relu().square()
        m2=y.mean(1).clamp_min(1.e-12)
        m4=y.square().mean(1).clamp_min(1.e-12)
        extra.append(t.stack((m2.log(),m4.log(),(m4/m2).log()),1))
    return t.cat((R,t.cat(extra)),1)
def extent(stats,policy):
    short=stats[1:5].mean()
    if policy=='Local':return short
    if policy=='Spectrum':return stats[10]
    if policy=='Excess':return short-stats[5]
    if policy=='Energy':return stats[9]
    if policy=='Contrast':return (stats[10]+short)*.5
    if policy=='Coherence':return (stats[9]+short)*.5-stats[5]
    if policy=='Contrastive':return t.tanh((short+stats[10])*.5-stats[5])
    if policy=='Bounded':return t.tanh(short)
    raise ValueError(policy)
class Context:
    def __init__(self,e,R,sub,policy="Local"):
        self.e=e;self.R=R;self.sub=sub;self.policy=policy
        i=self.i=t.arange(e.n,device='cuda',dtype=t.int32)
        self.visible=(e.f&sub)>0
        self.wide,self.pop,self.present=valid_reference(e.sim(i,geometry(e),sub)[:,2:],self.visible)
        r=e.sim(i,random_pair(e),sub)
        null=r[r>-2]
        self.mean=null.mean();self.sd=null.std()
        self.center=contact(self.mean,self.sd,self.wide,self.pop)
        self.link=e.sim(i,e.g,sub)
        X=R.view(15,4096,-1)[[v for v in range(15)if (1<<v)&sub]].reshape(-1,R.shape[-1])
        self.mu=X.mean(0);self.sig=X.std(0).clamp_min(1.e-6)
        self.ambient=None
    def ambient_field(self):
        if self.ambient is None:
            vals=t.cat([samples(self.e,self.R,j,self.sub)[:,6]for j in self.i.split(32768)])
            self.ambient=vals-vals[self.visible].mean()
        return self.ambient
    def inputs(self,seed):
        a=self.e.sim(self.i,self.i.new_full(self.i.shape,seed),self.sub)
        spread=samples(self.e,self.R,self.i[seed:seed+1],self.sub)[0]
        policy,_,variant=self.policy.partition("@")
        scale_z=extent((spread-self.mu)/self.sig,policy)
        z=scale_z*self.sd
        c=self.center[seed]
        if variant:
            common=.5*(self.mean+self.sd+self.pop)
            if variant in ("Global","Ambient"):c=common
            if variant in ("Half","Residual"):c=.5*(c+common)
            if variant in ("Dual","Symmetric"):
                a=a-.5*(self.center-c)
            if variant in ("Ambient","Symmetric","Residual","Norm"):
                b=self.ambient_field()
                a=a-.5*(b+b[seed])
            if variant in ("Receiver",):
                a=a-self.ambient_field()
        return a,c,z
    def activate(self,seed,m,mode,weights,dst,check=False):
        a,c,z=self.inputs(seed)
        bias=current(a,c,z,m)
        bias[~self.visible]=-1000
        if not bool(self.visible[seed]):bias.fill_(-1000)
        b=cpu(bias);amp=cpu(t.sigmoid(m['emit']*a))
        nedge=12 if mode=='Short'else 16
        rho=retention(m,mode)
        out=send(seed,nedge,dst,weights,b,amp,m['G'],rho)
        if check:
            mask,st=replay(seed,dst,nedge,weights,b,amp,m['G'],rho,False)
            assert mask.sum()==len(out['ids'])and mask[out['ids']].all()
            assert int(out['needs'].sum())==st['history']
        out.update(rho=float(rho),release=float(amp[seed]),scale_z=float(z/self.sd)if self.visible[seed]else 0.,observed=bool(self.visible[seed]))
        return out,(a,c,z)
class Field(SharedField):
    @t.inference_mode()
    def __init__(self,s,config=None):
        e=self.e=scene(s)
        self.s=s;self.n=e.n
        self.ctx=Context(e,statistics(e),ALL)
        self.link=self.ctx.link;self.present=self.ctx.present
        self.dst=cpu(e.g);self.x=cpu(e.x)
        self.weights={}
        cfg=read(U/f'data/{s}.json')if config is None else config
        assert cfg['source']==e.lock
        self.policy={k:d.get("policy","Local")for k,d in cfg["models"].items()}
        self.models={k:d["parameters"]for k,d in cfg["models"].items()}
        self.base=cfg['default']
        self.prepare(self.base)
        t.cuda.synchronize()
    def recipe(self,mode):
        k=self.base if mode in MODES else mode
        m=self.models[k]
        return k,m,12 if mode=='Short'else 16,retention(m,mode)
    @t.inference_mode()
    def one(self,seed,mode='V31',detail=False,check=False):
        k,m,_,_=self.recipe(mode)
        self.ctx.policy=self.policy.get(k,"Local")
        return self.ctx.activate(seed,m,mode,self.prepare(k),self.dst,check)[0]

def pack(ids,n):
    a=np.zeros(n,np.uint8);a[ids]=1
    assert len(ids)==a.sum()
    return np.packbits(a,bitorder='big')

