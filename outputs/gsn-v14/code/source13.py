"""Input contract for learning from exactly one paired frozen field.
No prompt list, IDs from an evaluation, target or text-head input."""
import sys,hashlib,json,os,zipfile,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
ROOT=Path(__file__).resolve().parents[1]
R=Path(os.environ['R12'])
V=ROOT.parent/'gsn-v12'
scenes=('horse','garden','room','lounge','scan24','scan97','bonsai','truck')
teachers=('dinov3','radio','sam2','sam1')
def hashbytes(b):return hashlib.sha256(b).hexdigest()
def device(x):return torch.as_tensor(x,device='cuda')
def save(name,model,W,notes=None,weights=None,idx=None):
    assert torch.isfinite(W).all()
    y=W.clamp(0,1)
    y.fill_diagonal_(1.);y[0]=0;y[:,0]=0
    a=(y*255).round().byte().cpu().numpy().tobytes()
    if idx is None:idx=model.ib
    tag=model.key
    meta=dict(feature=model.meta['feature_sha'],scene=model.sc,teacher=model.t,n=model.meta['n'],idx=hashbytes(idx),W=hashbytes(a),method=name,source=model.sources.copy(),notes=notes or {})
    if weights is not None:meta['time']=weights
    d=R/'learn'/name;d.mkdir(exist_ok=True,parents=True)
    (d/(tag+'.aff')).write_bytes(a);(d/(tag+'.idx')).write_bytes(idx)
    (d/(tag+'.json')).write_text(json.dumps(meta))
class Field:
    def __init__(self,sc,t):
        self.sc=sc;self.t=t;self.key=sc+'_'+t
        p=ROOT/'ply'/sc
        m=self.meta=json.loads((p/(t+'.json')).read_text())
        n=self.n=m['n']
        assert sc==m['scene']and t==m['teacher']
        cloud=np.memmap(p/(t+'.ply'),dtype='<f4',mode='r',offset=m['header'],shape=(n,110))
        self.sources={}
        self.ib=None
        self.B=self.get('linked')
        self.ix=device(np.frombuffer(self.ib,'<u2').astype('i8'))
        assert len(self.ix)==n
        self.mass=torch.bincount(self.ix,minlength=2048).float()
        self.mass[0]=0
        raw=cloud[:,61:93].copy()
        assert hashbytes(raw)==m['feature_sha'] and hashbytes(cloud[:,:61].copy())==m['geometry_sha']
        self.F=normalize(device(raw))
        self.X=device(cloud[:,:3].copy())
        self.C=(device(cloud[:,6:9].copy())*.28209479177+.5).clamp(0,1)
        self.opacity=device(cloud[:,54].copy()).sigmoid()
        self.spread=device(cloud[:,55:57].copy()).exp()
        self.par=json.loads((ROOT/'models/time12'/(self.key+'.json')).read_text())
        assert self.par['feature_sha']==m['feature_sha']
        g=np.fromfile(R/'eval'/(sc+'.adj'),'<u4').reshape(n,12)
        assert hashbytes(g)==self.par['adj_sha']
        self.adj=device(g.astype('i8'))
    def get(self,name):
        path=V/('metrics/self12_weights.zip' if name in ['link24','hsmall','hlarge','hwide']else 'models/linked12.zip')
        with zipfile.ZipFile(path)as z:
            stem=name+'/'+self.key;meta=json.loads(z.read(stem+'.json'))
            assert meta['feature']==self.meta['feature_sha']and meta['teacher']==self.t and meta['scene']==self.sc
            b=z.read(stem+'.aff');ib=z.read(stem+'.idx')
            assert hashbytes(ib)==meta['idx']and hashbytes(b)==meta['W']
            if self.ib is None:self.ib=ib
            assert self.ib==ib
            self.sources[name]=meta['W']
            return device(np.frombuffer(b,'u1').reshape((2048,2048)).copy()).float()/255.
    def pool(self,x,w=None):
        if w is None:w=torch.ones_like(self.opacity)
        s=torch.zeros((2048,x.shape[1]),device='cuda').index_add_(0,self.ix,x*w[:,None])
        return s/torch.bincount(self.ix,weights=w,minlength=2048).clamp_min(1e-5)[:,None]
    def contact(self):
        # Weighted near-contact graph. Calibrate scale with local sampling density.
        n=self.n;k=2048
        u=self.ix;v=u[self.adj]
        d=(self.X[:,None]-self.X[self.adj]).square().sum(-1)
        scale=d[:,5].clamp_min(1.e-10).sqrt()
        sync=torch.exp(-d/(scale[:,None]*scale[self.adj]).clamp_min(1.e-10))
        af=(self.opacity[:,None]*self.opacity[self.adj]).sqrt()
        def add(w):
            x=torch.bincount((u[:,None]*k+v).flatten(),weights=w.flatten(),minlength=k*k).reshape(k,k)
            x=x+x.T;x[0]=0;x[:,0]=0
            return x
        A=add(af*sync)
        A.fill_diagonal_(0.)
        return A
def main(fn,keys):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.24)
    with torch.no_grad():
        for t in teachers:
            for sc in scenes:
                tic=time.time();m=Field(sc,t)
                fn(m,keys)
                print(t,sc,round(time.time()-tic,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
                del m
