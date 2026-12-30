"""Post-hoc ablation across all scenes. No inference-time representative or mask lookup."""

import ctypes as ct
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from binary import Graph
from fit import Evidence, gates
from native import ptr


def build():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "conflict.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-fPIC",
                "-std=c++17",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        f = ct.CDLL(str(so)).conflicts
        f.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5
        f.restype = ct.c_int
        return f


def prune(fn, ev, labels, conf, score, level):
    edge = np.flatnonzero(score >= level)
    # Ascending order of original edge IDs breaks ties.
    edge = edge[np.argsort(-score[edge], kind="stable")]
    src = np.ascontiguousarray(ev.pre[edge], dtype="i4")
    dst = np.ascontiguousarray(ev.net.dst[edge], dtype="i4")
    n, v = labels.shape
    comp = np.empty(n, "i4")
    assert n == len(ev.net.Bn) and labels.shape == conf.shape
    refused = fn(n, v, len(src), ptr(src), ptr(dst), ptr(labels), ptr(conf), ptr(comp))
    allow = (score >= level) & (comp[ev.pre] == comp[ev.net.dst])
    return gates(ev.net, allow), dict(
        denied_checks=refused, removed=int(len(src) - allow.sum())
    )


from pulse import Network
from regions import PAIRS
def sparse(ev, w, theta, decay=.85):
    keep=w>0
    ptr=np.r_[0,np.cumsum(keep,dtype='i4')]
    return Network(ptr[ev.net.row].astype('i4'),ev.net.dst[keep].astype('i4'),w[keep].astype('f4'),-theta.astype('f4'),decay)
def adapt(ev,score):
    # Beta(1,3) inference for an incoming contradiction rate. 1 effective observation per labeled incoming edge.
    z=np.load(ev.dat)
    other=z['other']+.5*z['amb']; support=other+z['same']
    def agg(x):return np.bincount(ev.net.dst,x,minlength=len(ev.net.Bn))
    mass=agg(support/(1+support))
    risky=agg(other/(1+support))
    theta=(.75+.13*(risky+1)/(mass+4)).astype('f4')
    return theta
def medoid(folder,obs):
    import torch
    f=[];w=[]
    for t in obs['views']:
        d=folder/'obs'/f'fr{t}.npz'
        if not d.exists():return
        a=np.load(d)
        f.append(a['f']);w.append(np.minimum(1.,a['peak']/.10))
    # Select an observed teacher vector, with no update to its coordinates.
    s=np.load(folder/'obs'/'scene.npz')['f'].copy()
    for start in range(0,len(s),20000):
        k=slice(start,start+20000)
        x=np.stack([a[k] for a in f]).astype('f4')
        wt=np.stack([a[k] for a in w])
        mean=(x*wt[...,None]).sum(0)
        dot=np.einsum('tni,ni->tn',x,mean);dot[wt<.05]=-np.inf
        i=dot.argmax(0);j=np.flatnonzero(wt.max(0)>=.05)
        s[start+j]=x[i[j],j]
    s/=np.maximum(np.linalg.norm(s,axis=1,keepdims=True),1e-8)
    return s
def make(fn,r):
    o=dict(np.load(r/'data/observations.npz'))
    labels=np.ascontiguousarray(o['labels'].T,'i4')
    conf=np.ascontiguousarray(o['conf'].T,'f4')
    d=r/'models';d.mkdir(exist_ok=True)
    stats={}
    med=medoid(r,o)
    for kind,prefix in [('ray','gsn'),('knn','matched')]:
        ev=Evidence(r/'data',kind)
        score=ev.score('votes')
        net,ct=prune(fn,ev,labels,conf,score,.75)
        theta=adapt(ev,score)
        ct.update(open=int((score>=.75).sum()),total=len(score),n=len(theta),theta=np.quantile(theta,[0,.1,.5,.9,1]).tolist())
        stats[kind]=ct
        Graph.compile(net).save(d/(prefix+'_check.npz'))
        def plain(name,mask):Graph.compile(gates(ev.net,mask)).save(d/(prefix+'_'+name+'.npz'))
        plain('cos',ev.ff>=.85)
        plain('max',score>=theta[ev.net.dst])
        # 2 experiments with identical W and only the bias changed.
        for name,th in [('snn',theta),('fixed',np.full_like(theta,.79))]:
            sn=sparse(ev,np.where(score>=.75,score,0),th)
            sn.save(d/(prefix+'_'+name+'.npz'))
        if med is not None:
            sim=np.einsum('ij,ij->i',med[ev.pre],med[ev.net.dst])
            plain('med',sim>=.85)
    (d/'ablate.json').write_text(json.dumps(stats,indent=2))
    print(r.name,stats['ray'])
if __name__=='__main__':
    fn=build()
    for key in sys.argv[2:] or PAIRS:make(fn,Path(sys.argv[1])/'scenes'/key)
