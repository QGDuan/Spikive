"""Prove by construction and verify when a longer window can lose a receiver.

Timing changes can move a presynaptic emission too early for a later arrival.
Finite windows need not induce nested sets. The unlimited-memory control is
still an upper bound under the shared graph, nonnegative inputs and same route.
"""
import argparse
import json
import struct
import tempfile
import zlib
from pathlib import Path
import numpy as np
from temporal import ROOT,SCENES,Temporal
from temporal_benchmark import read,fnv

def counterexample():
    # S=0, u1...u4=1...4, A=5, B=6. Input times at A are 1, 2 and 4.
    # B receives from u4 at 5, and from A at 3 or 5.
    graph=[[(1,4095),(5,2200)],[(2,4095),(5,2200)],[(3,4095)],
           [(4,4095),(5,4095)],[(6,2200)],[(6,2200)],[]]
    n=len(graph)
    ends=np.cumsum(list(map(len,graph)))
    packed=np.array([n,ends[-1],0,*ends,*[(v<<12)|w for row in graph for v,w in row]],'<u4')
    with tempfile.TemporaryDirectory() as td:
        folders=Path(td)
        for k in ('models','tokens','metrics'):(folders/k).mkdir()
        model=folders/'models'
        (folders/'metrics/gates.json').write_text(json.dumps({'pulse':{'full':{'W':[0]*8,'B':0}}}))
        # Empty support leaves the local route active. No inhibition is needed.
        table=struct.pack('<IIIII',n,1,1,1,0)+bytes([0,0,0])+bytes(3*n)
        (folders/'tokens/toy.bin').write_bytes(zlib.compress(table))
        for path in ('rbf','relay'):packed.tofile(model/f'toy_{path}.bin')
        np.ones((n,2),'<f4').tofile(model/'toy_stats.bin')
        np.zeros(n,'u1').tofile(model/'toy_trust.bin')
        np.zeros((2,n),'u1').tofile(model/'toy_temporal.bin')
        d=Temporal('toy',net=folders)
        data={}
        for mode in ('same','short','three','carry'):
            ids,stops,_=d.click(0,mode)
            times=np.repeat(np.arange(len(stops)),np.diff(np.r_[0,stops]))
            m=np.full(n,-1)
            m[ids]=times
            data[mode]=m.tolist()
    assert data['same'][5:]==[4,5]
    assert data['short'][5:]==[2,-1]
    assert data['three'][5:]==[2,5]
    assert data['carry'][5:]==[2,5]
    return dict(inputs=graph,firing_times=data)

def scene(arm,sc):
    net=None
    if arm!='old':
        from stage import source
        net=source(sc,arm)/'net'
    name=sc if arm=='old' else f'{sc}_{arm}'
    d=Temporal(sc,net,ROOT/f'models/{name}_temporal.bin')
    rows=read(ROOT/f'metrics/cpu_{arm}_{sc}.csv')
    modes=('same','short','three','carry','adaptive','guarded','scale','consensus','stop','window')
    pairs=(('same','short'),('short','three'),('same','three'),('guarded','adaptive'),('adaptive','window'))
    groups={k:{} for k in modes}
    for r in rows:
        if r['method'] in groups:
            groups[r['method']][r['direction'],r['idx'],r['click']]=r
    counts={a+'_'+b:dict(loss=0,gain=0,removed=0,added=0) for a,b in pairs}
    data={};samples=[]
    for key,q in groups['same'].items():
        seed=int(q['seed'])
        for mode in modes:
            ids,_,_=d.click(seed,mode)
            assert fnv(ids)==int(groups[mode][key]['hash'])
            data[mode]=set(map(int,ids))
        assert all(data[m]<=data['carry'] for m in modes)
        for a,b in pairs:
            drop=data[a]-data[b];extra=data[b]-data[a]
            rec=counts[a+'_'+b]
            rec['loss']+=bool(drop);rec['gain']+=bool(extra)
            rec['removed']+=len(drop);rec['added']+=len(extra)
            if a=='same' and b=='short' and drop and len(samples)<2:
                samples.append(dict(seed=seed,absent_receiver=min(drop),n0=len(data[a]),n1=len(data[b])))
    return dict(scene=sc,arm=arm,queries=len(groups['same']),conditions=counts,examples=samples)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arms',nargs='+',default=['old'])
    args=ap.parse_args()
    demo=counterexample()
    out={}
    for arm in args.arms:
        results=[scene(arm,sc) for sc in SCENES]
        summary={k:{field:sum(r['conditions'][k][field] for r in results)
                    for field in row} for k,row in results[0]['conditions'].items()}
        out[arm]=dict(n=sum(r['queries'] for r in results),summary=summary,details=results)
        print(arm,summary,flush=True)
    (ROOT/'metrics/temporal_order.json').write_text(json.dumps(dict(demo=demo,arms=out),indent=2)+'\n')
if __name__=='__main__':main()
