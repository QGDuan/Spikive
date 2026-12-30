"""Ablate the decided last propagation pass. The original gate decision is kept
per click except for explicitly forcing pass two. Never submit annotations to a decoder."""
import ctypes as ct
import functools
import gc
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
import score_rbf as S
from relay_engine import Relay
from bench import FastReadout,native
from compare_rbf import run

METHODS=['fixedRoute','memoryRoute','strongRoute','forceRoute','openRoute']
@functools.lru_cache(None)
def build():
    with tempfile.TemporaryDirectory() as td:
        dst=Path(td)/'route.so'
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        f=ct.CDLL(str(dst)).replay
        p,u=ct.c_void_p,ct.c_uint32
        f.argtypes=[u,p,p,p,u,u,p,p,p]
        f.restype=ct.c_uint64
        return f

class Study:
    def __init__(self,path,methods,fn):
        self.net=Relay(path.name)
        self.table=FastReadout(path.name,fn)
        if self.net.n!=self.table.n:raise ValueError('scene mismatch')
        self.ones=np.ones(self.net.n,'u1')
        self.replay=build()
    def decode(self,s):
        if s<0:return {k:(np.empty(0,'i4'),[],0) for k in METHODS}
        ids,ends,_=self.net.click(s)
        second=bool(self.net.meta[0])
        yes=self.table.predict(s)[0].astype('u1')
        def trial(mode,force=False,unchecked=False):
            stage=second or force
            net=self.net.remote if stage else self.net.core
            allow=yes if stage and not unchecked else self.ones
            reads=self.replay(net.n,*net.head,allow.ctypes.data,s,mode,*net.tail[1:])
            z=net.ends[:int(net.nw[0])].copy()
            return net.ids[:z[-1]].copy(),z,reads
        match=trial(0)
        assert np.array_equal(ids,match[0]) and np.array_equal(ends,match[1])
        return dict(zip(METHODS,[match,trial(1),trial(2),trial(0,True),trial(0,unchecked=True)]))

@torch.no_grad()
def main():
    device=S.setup_device();fn=native();cases=list(S.cases(False))
    rows={k:[] for k in METHODS}
    for sc in S.SCENES:
        items=[r for r in cases if r['scene']==sc]
        for r,_ in S.evaluate_scene(S.RUN,sc,items,METHODS,None,{},fn,factory=Study):
            rows[r['method']].append(r)
        print(sc,len(rows[METHODS[0]]),flush=True)
        gc.collect();torch.cuda.empty_cache()
    for tag,data in rows.items():
        assert len(data)==761
        S.save(S.METRICS/f'scores_{tag}.csv',data)
    prev=S.read(S.METRICS/'scores_relay.csv')
    for a,b in zip(rows['fixedRoute'],prev):
        assert all(str(a[k])==b[k] for k in ('scene','idx','click','view','seed','n','hash','waves','iou'))
    run(['relay',*METHODS],'_routes')
@torch.no_grad()
def images():
    from atlas import D
    device=S.setup_device();fn=native();cases=list(S.cases(True))
    dst=D.parent/'routes';dst.mkdir(exist_ok=True)
    expected={S.key(r):r for k in METHODS for r in S.read(S.METRICS/f'scores_{k}.csv')}
    for sc in S.SCENES:
        items=[r for r in cases if r['scene']==sc and r['click']==0]
        for r,_ in S.evaluate_scene(S.RUN,sc,items,METHODS,dst,{},fn,factory=Study):
            ref=expected[S.key(r)]
            assert all(str(r[k])==ref[k] for k in ('n','hash','waves','iou'))
        print(sc,flush=True)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    if '--images' in sys.argv:images()
    else:main()
