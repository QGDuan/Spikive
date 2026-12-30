"""Check the two-slot deployment recurrence against full pulse histories.

Uses no GPUs. Run --all for all released clicks. Also checks a hand-built
graph with a delayed bridge and a separate path requiring a learned veto.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import tempfile
import zlib
import numpy as np
from temporal import ROOT,OLD,SCENES,Temporal
from temporal_benchmark import Relay,read,fnv
from temporal_budget import vote_impl

def toy():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        for a in ('models','tokens','metrics'):(root/a).mkdir()
        (root/'metrics/gates.json').write_text(json.dumps({'pulse':{'full':{'W':[0]*8,'B':0}}}))
        # seed -> 1,2,6,7. Node 3 receives subthreshold input on waves 2,3,
        # 8 receives two inputs on wave 2. 5 and 9 are their strong children.
        n=10
        adj=[[(1,4095),(2,4095),(6,4095),(7,4095)],
             [(3,2211)],[(4,4095)],[(5,4095)],[(3,2211)],[],
             [(8,2047)],[(8,2048)],[(9,4095)],[]]
        k=np.cumsum([len(a) for a in adj]).tolist()
        g=np.array([n,k[-1],0,*k,*[(j<<12)|w for a in adj for j,w in a]],'<u4')
        model=root/'models'
        for graph in ('rbf','relay'):g.tofile(model/f'x_{graph}.bin')
        np.ones((n,2),'<f4').tofile(model/'x_stats.bin')
        np.zeros(n,'u1').tofile(model/'x_trust.bin')
        # Fewer than 3 supported views keeps the local branch.
        row=struct.pack('<III',2,2,1)+bytes([0,200])+bytes([1,0,128,1,0,0])
        a=np.zeros(n,'<u2');a[8]=1
        token=struct.pack('<II',n,2)+2*(row+a.tobytes()+bytes([240]*n))
        (root/'tokens/x.bin').write_bytes(zlib.compress(token))
        m=np.zeros((2,n),'u1');m[0,3]=1;m[1,8]=25
        m.tofile(model/'x_temporal.bin')
        net=Temporal('x',net=root)
        expected={'same':[0,1,2,6,7,4,8,9],'adaptive':[0,1,2,6,7,4,3,5],
                  'guarded':[0,1,2,6,7,4,3],'stop':[0,1,2,6,7,4],
                  'window':[0,1,2,6,7,4,8,3,9,5]}
        for _ in range(3):
            net.query=2**32-4
            for mode,ref in expected.items():
                ids,ends,reads=net.click(0,mode)
                assert ids.tolist()==ref and ends[-1]==len(ids)
                if mode=='adaptive':
                    assert net.trace()['delayed']==1 and net.trace()['blocked']==1
            assert len(net.click(-1)[0])==0
            for s in (-2,10):
                try:net.click(s)
                except ValueError:pass
                else:raise AssertionError('invalid ID accepted')
        # Three-way coincidence and expiry. The first two inputs are strictly
        # below threshold. A strong 3rd input would be a false positive here.
        k3=[[(1,4095),(2,4095),(6,4095)],
            [(3,1365)],[(4,4095)],[(5,4095)],[(3,1365)],[],
            [(7,4095)],[(8,4095)],[(3,1365)],[]]
        ends=np.cumsum([len(a) for a in k3]).tolist()
        z=np.array([n,ends[-1],0,*ends,*[(j<<12)|w for a in k3 for j,w in a]],'<u4')
        z.tofile(model/'x_rbf.bin')
        m[1,8]=0;m.tofile(model/'x_temporal.bin')
        alt=Temporal('x',net=root)
        for window in (1,0,3,1,3,0):
            alt.model[0,3]=window
            ids,ends,reads=alt.click(0)
            assert (3 in ids)==(window==3)
            assert (5 in ids)==(window==3)
            if window==3:assert alt.trace()['delayed_more']==1
        return dict(paths=5,repeated_wraparounds=3,expiry_repetitions=6,missing_and_invalid=True)

def reference(d,seed,mode,second,baseline,p,w):
    graph=d.remote if second else d.graph
    row=graph[2:3+d.n];edge=graph[d.n+3:]
    if second:permit=(p>=13770)&(100*p>=53*w)
    elif mode in ('adaptive','guarded','stop'):
        permit=(w<27540)|(100*p>=d.model[1].astype('i4')*w)
    else:permit=np.ones(d.n,bool)
    history={};ids=[int(seed)];ends=[1];a=0;t=1
    active={int(seed)};denied=set();delayed=0;reads=0
    while a<len(ids):
        stop=len(ids)
        for h in range(a,stop):
            i=ids[h]
            if mode=='guarded' and not second and i not in baseline:continue
            reads+=int(row[i+1]-row[i])
            for z in edge[row[i]:row[i+1]]:
                raw=int(z);j=raw>>12;weight=raw&4095
                if j in active or j in denied:continue
                width=int(d.model[0,j]) if mode!='stop' else 0
                old=history.setdefault(j,[])
                old.append((t,weight))
                if sum(mv for tick,mv in old if tick>=t-width)<4095:continue
                if not permit[j]:
                    denied.add(j);continue
                if sum(mv for tick,mv in old if tick==t)<4095:delayed+=1
                ids.append(j);active.add(j)
        a=stop;t+=1
        if len(ids)>stop:ends.append(len(ids))
    return ids,ends,reads,delayed,len(denied)

def check(full):
    driver=vote_impl();report={'toy':toy(),'scenes':[]}
    old=read(ROOT/'metrics/temporal_cpu_t1.csv')
    for sc in SCENES:
        refs=[r for r in old if r['scene']==sc and r['method']=='adaptive']
        decoder=Temporal(sc)
        control=Relay(sc)
        if not full:refs=refs[:2]
        local=second=0
        for rec in refs:
            s=int(rec['seed']);base=control.click(s)
            route=bool(control.meta[0]);source=set(map(int,control.core.ids[:control.local_n]))
            core_reads=int(np.diff(control.core.row)[list(source)].sum())
            p=np.zeros(decoder.n,'i4');w=p.copy()
            driver(decoder.buf,s,p.ctypes.data,w.ctypes.data)
            if route:second+=1
            else:local+=1
            for mode in ['guarded','adaptive']:
                ids,ends,reads=decoder.click(s,mode)
                if mode=='adaptive':
                    assert fnv(ids)==int(rec['hash']) and len(ends)==int(rec['waves'])
                    assert reads==int(rec['reads']) and len(ids)==int(rec['n'])
                if mode=='guarded' and not route:
                    row=decoder.graph[2:decoder.n+3]
                    edges=decoder.graph[3+decoder.n:]
                    shell=set(source)
                    for i in source:shell.update(map(int,edges[row[i]:row[i+1]]>>12))
                    assert set(ids)<=shell
                pyids,pyends,pyreads,pydelay,pyblock=reference(decoder,s,mode,route,source,p,w)
                assert np.array_equal(pyids,ids) and np.array_equal(pyends,ends)
                assert core_reads+pyreads==reads
                # The lag count is the number of *events first passing* with
                # historical input. Later same-wave arrivals are not evaluated.
                assert decoder.trace()['delayed']==pydelay and decoder.trace()['blocked']==pyblock
        report['scenes'].append(dict(scene=sc,checked=len(refs),local=local,second=second))
        print(sc,len(refs),flush=True)
    report['compared_events']=sum(2*s['checked'] for s in report['scenes'])
    report['failures']=0
    if full:
        assert report['compared_events']==802
        (ROOT/'metrics/temporal_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true')
    check(p.parse_args().all)
