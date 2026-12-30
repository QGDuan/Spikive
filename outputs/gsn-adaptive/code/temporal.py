"""Two bytes per Gaussian: learn a rectangular pulse window and stopping bias.

CPU only. fit() sees the existing directed graph and training-view tokens.
To load a checkpoint pass net=Path(.../samples/step/net), otherwise defaults
refer to the original eight reconstructions. No GPU or label files are used.
"""
from __future__ import annotations
import argparse
import ctypes as ct
import functools
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import zlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent/'gsn-rbf-pulse'
LAB = ROOT.parent/'gsn-lab'
SCENES = ('scan97','scan24','room','truck','garden','horse','lounge','bonsai')
MODES = ('adaptive','window','stop','same','carry','short','three','local','guarded','consensus','scale')
DEFAULT_COSTS = (3,3,3,2)
VERSION = 'T1.0'

def _paths(sc,net,model):
    if not isinstance(sc,str) or not sc.replace('_','').isalnum():
        raise ValueError('invalid scene name')
    root = Path(net) if net else OLD
    lab = root if (root/'tokens').is_dir() else LAB
    if net and not (root/'tokens').is_dir() and root.resolve()!=OLD.resolve():
        raise FileNotFoundError(root/'tokens')
    dst = Path(model) if model else (root if net and root.resolve()!=OLD.resolve() else ROOT)/'models'/f'{sc}_temporal.bin'
    return root/'models',lab,dst

def _graph(path):
    a=np.fromfile(path,dtype='<u4')
    n,e=map(int,a[:2])
    if not 0<n<=1<<20 or len(a)!=n+e+3 or path.stat().st_size!=len(a)*4:
        raise ValueError(f'bad graph header {path}')
    row=a[2:3+n];edges=a[n+3:]
    if (row[0] or row[-1]!=e or (row[1:]<row[:-1]).any() or
            ((edges>>12)>=n).any() or ((edges&4095)<1365).any()):
        raise ValueError(f'bad graph or sub-minimum current {path}')
    return a

def _table(path,n):
    b=zlib.decompress(path.read_bytes())
    nn,k=struct.unpack_from('<II',b)
    if nn!=n or not 1<=k<=32:raise ValueError('token mismatch')
    off=8
    for _ in range(k):
        h,w,r=struct.unpack_from('<III',b,off)
        off+=12
        stride=r+2
        end=off+w+h*stride+3*n
        if (end>len(b) or not 1<=h<=65536 or not 1<=w<=1+8*r
                or stride*h>=2**31 or b[off]!=0):
            raise ValueError('invalid token dimensions')
        code=np.ndarray((h,),'<u2',b,off+w,(stride,))
        ix=np.frombuffer(b,'<u2',n,off+w+h*stride)
        if code.max()>=w or ix.max()>=h:raise ValueError('invalid token index')
        off=end
    if off!=len(b):raise ValueError('trailing token data')
    return b

@functools.lru_cache(None)
def _native():
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'temporal.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(path)],check=True)
        lib=ct.CDLL(str(path))
        p,u,q=ct.c_void_p,ct.c_uint32,ct.c_char_p
        lib.learn.argtypes=[p,q,p,u,u,u,p,p,p]
        lib.learn.restype=ct.c_int
        lib.temporal.argtypes=[p,p,q,p,p,p,p,u,u,u,p,p,p,p]
        lib.temporal.restype=ct.c_uint64
        return lib

def _sha(a):
    return hashlib.sha256(a).hexdigest()

def fit(sc,net=None,dest=None,*,probes=1024,validation=128,seed=19437,budget=8192,
        costs=DEFAULT_COSTS):
    """Fit on independent uniform emitter probes, no labels or click files.

    Probes are synthetic single-neuron impulses in the frozen graph. The last
    validation probes are excluded from fitting. They evaluate the event-level
    proxy, not the final masks or generalization to new camera views.
    """
    base,lab,dst=_paths(sc,net,dest)
    graph=_graph(base/f'{sc}_rbf.bin')
    n=int(graph[0])
    table=_table(lab/'tokens'/f'{sc}.bin',n)
    if not(0<probes and validation>0 and probes+validation<=n and 1<=budget<=2**30):
        raise ValueError('invalid training budget')
    cost=np.ascontiguousarray(costs,dtype='<i4')
    if cost.shape!=(4,) or (cost<0).any() or (cost>32).any():raise ValueError('invalid costs')
    emitters=np.random.default_rng(seed).choice(n,probes+validation,replace=False).astype('<u4')
    model=np.zeros((2,n),'u1');mt=np.zeros(20,'<u8')
    run=_native().learn
    t0=time.perf_counter()
    status=run(graph.ctypes.data,table,emitters.ctypes.data,probes,validation,budget,
               cost.ctypes.data,model.ctypes.data,mt.ctypes.data)
    elapsed=time.perf_counter()-t0
    if status:raise RuntimeError(status)
    counts=lambda x:{int(k):int(c) for k,c in zip(*np.unique(x,return_counts=True))}
    m=list(map(int,mt));a,b,c,d,e,f,g,h=m[9:17]
    info=dict(version=VERSION,scene=sc,n=n,probe_seed=seed,probes=probes,validation_probes=validation,
              costs=cost.tolist(),budget=budget,train_usable=m[3],validation_usable=m[4],
              training_budget_hits=m[17],validation_budget_hits=m[18],
              training_events_by_lag=m[5:9],training_votes=m[0],supported_neurons=m[1],
              training_regularized_gain=m[2],window=counts(model[0]),stop=counts(model[1]),
              validation=dict(original_sync_rejected_bad=a,original_sync_retained_bad=b,
                              original_sync_rejected_good=c,original_sync_retained_good=d,
                              delayed_blocked_bad=e,delayed_permitted_bad=f,
                              delayed_blocked_good=g,delayed_permitted_good=h,
                              event_gain=a-int(cost[0])*c+h-int(cost[1])*f),
              fit_s=elapsed,graph_sha256=_sha(graph),table_sha256=_sha(table),
              fit_probes_sha256=_sha(emitters[:probes]),model_sha256=_sha(model))
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as fp:
        fp.write(model.tobytes())
        tmp=Path(fp.name)
    tmp.replace(dst)
    dst.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    return dst

class Temporal:
    """One decoder instance per thread. Modes same/carry fix the prior routing
    decision and change only the final pulse law. 'local' uses learned timing
    without any additional visibility tests at query time. Guarded mode
    constrains the local route to a one-hop extension of the original mask.
    """
    def __init__(self,sc,net=None,model=None,mode='adaptive'):
        base,lab,path=_paths(sc,net,model)
        self.graph=_graph(base/f'{sc}_rbf.bin')
        self.remote=_graph(base/f'{sc}_relay.bin')
        self.n=n=int(self.graph[0])
        if int(self.remote[0])!=n:raise ValueError('network mismatch')
        self.buf=_table(lab/'tokens'/f'{sc}.bin',n)
        self.stats=np.fromfile(base/f'{sc}_stats.bin','<f4').reshape(n,2)
        self.trust=np.fromfile(base/f'{sc}_trust.bin','u1')
        pars=json.loads((lab/'metrics/gates.json').read_text())['pulse']
        d=pars.get('room' if sc=='lounge' else sc,pars['full'])
        self.params=np.array([*d['W'],d['B']],'<f8')
        if (self.params.shape!=(9,) or not np.isfinite(self.params).all() or
            len(self.trust)!=n or not np.isfinite(self.stats).all() or
            (self.stats[:,0]<1).any() or (self.stats[:,0]>n).any()):
            raise ValueError('invalid gate input')
        self.model=np.fromfile(path,dtype='u1').reshape(2,n)
        if not np.isin(self.model[0],[0,1,3]).all() or not np.isin(self.model[1],[0,1,25,40,53]).all():
            raise ValueError('invalid policy')
        if path.with_suffix('.json').exists():
            data=json.loads(path.with_suffix('.json').read_text())
            if (data['scene']!=sc or data['graph_sha256']!=_sha(self.graph) or
                    data['table_sha256']!=_sha(self.buf) or data['model_sha256']!=_sha(self.model)):
                raise ValueError('model provenance mismatch')
        self.mode=mode
        self.cells=np.zeros((n,6),'<u4')
        self.query=0
        self.ids=np.empty(n,'i4')
        self.ends=np.empty(n,'i4')
        self.meta=np.zeros(11,'u4')
        self.head=(self.graph.ctypes.data,self.remote.ctypes.data,self.buf,
                   self.stats.ctypes.data,self.trust.ctypes.data,self.params.ctypes.data,self.model.ctypes.data)
        self.tail=tuple(x.ctypes.data for x in (self.cells,self.ids,self.ends,self.meta))
        self.run=_native().temporal

    def click(self,seed,mode=None):
        self.meta.fill(0)
        if seed==-1:return np.empty(0,'i4'),np.empty(0,'i4'),0
        if not isinstance(seed,(int,np.integer)) or not 0<=seed<self.n:
            raise ValueError('invalid seed ID')
        code=MODES.index(mode if mode is not None else self.mode)
        if self.query>=2**32-2:
            self.query=0;self.cells.fill(0)
        reads=self.run(*self.head,int(seed),self.query+1,code,*self.tail)
        self.query+=2
        k=int(self.meta[0])
        return self.ids[:self.ends[k-1]].copy(),self.ends[:k].copy(),int(reads)

    def export(self,path):
        """Return raw policy bytes for web export. The graph order must be unchanged."""
        self.model.tofile(path)

    def trace(self):
        return dict(zip(('waves','second','first_n','delayed','blocked','checked','effective_views',
                         'first_admitted','delayed_1','delayed_more','first_waves'),map(int,self.meta)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scenes',nargs='*')
    p.add_argument('--net',type=Path)
    p.add_argument('--dest',type=Path,help='model directory')
    p.add_argument('--probes',type=int,default=1024)
    p.add_argument('--budget',type=int,default=8192)
    p.add_argument('--seed',type=int,default=19437)
    args=p.parse_args()
    for scene in args.scenes or SCENES:
        path=fit(scene,args.net,args.dest/f'{scene}_temporal.bin' if args.dest else None,
                 probes=args.probes,budget=args.budget,seed=args.seed)
        z=json.loads(path.with_suffix('.json').read_text())
        print(scene,round(z['fit_s'],3),z['window'],z['stop'],z['training_events_by_lag'],
              z['validation']['event_gain'],flush=True)
