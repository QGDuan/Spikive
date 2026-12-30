"""Mode 10 acceptance. No GT, fitting, tuning, or projection performed here.

For every available query and 128 reserved probes per network, compare mode
10 to an independently chosen pre-existing branch. In particular, a fallback
must not read any additional edges and both traces must agree exactly.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import tempfile
import struct
import zlib
from collections import Counter
import numpy as np
from temporal import ROOT,SCENES,Temporal
from temporal_benchmark import read,fnv

M=ROOT/'metrics'
ARMS=('old','control','guided')

def boundary_tests():
    """Synthetic fixtures isolate branch selection, including the exact tie."""
    n=64
    adj=[[(1,4095),(2,4095)],[(3,2200)],[(4,4095)],[],[(3,2200)]]+[[] for _ in range(n-5)]
    row=np.cumsum(list(map(len,adj)))
    graph=np.array([n,row[-1],0,*row,*[(j<<12)|w for h in adj for j,w in h]],'<u4')
    with tempfile.TemporaryDirectory() as td:
        src=Path(td)
        for part in ('models','tokens','metrics'):(src/part).mkdir()
        (src/'metrics/gates.json').write_text(json.dumps({'pulse':{'full':{'W':[0]*8,'B':-1}}}))
        for graph_type in ('rbf','relay'):graph.tofile(src/f'models/edge_{graph_type}.bin')
        a=np.ones((n,2),'<f4');a[:,1]=.5;a.tofile(src/'models/edge_stats.bin')
        np.zeros(n,'u1').tofile(src/'models/edge_trust.bin')
        weights=np.zeros((2,n),'u1');weights[0,3]=1;weights.tofile(src/'models/edge_temporal.bin')
        obs=struct.pack('<III',1,2,1)+bytes([0,255,1,0,128])+bytes(2*n)+bytes([255]*n)
        cases=[]
        for views in (2,4):
            (src/'tokens/edge.bin').write_bytes(zlib.compress(struct.pack('<II',n,views)+views*obs))
            net=Temporal('edge',net=src)
            for g in (1,7,8,9,13):
                net.stats[0,0]=g
                net.query=2**32-2
                ids,_,reads=net.click(0,'scale');trace=net.trace()
                expected=5 if views>=3 and g<=8 else 4
                assert len(ids)==expected
                assert trace['first_admitted']==(4 if views>=3 and g<=12 else 0)
                assert reads==(10 if expected==5 else 5)
                cases.append(dict(views=views,estimate=g,selected=len(ids)))
        net.stats[0,0]=9;net.params[-1]=1.
        assert len(net.click(0,'scale')[0])==5 and net.trace()['second']==1
        net.params[-1]=-1.
        net.stats[6,0]=2
        assert net.click(6,'scale')[0].tolist()==[6] and net.trace()['first_admitted']==0
        return dict(fixed_cases=cases,relay_bypass=True,singleton=True,wraparound=True)

def one(sc,arm):
    name=sc if arm=='old' else f'{sc}_{arm}'
    model=ROOT/f'models/{name}_temporal.bin'
    cfg=json.loads(model.with_suffix('.json').read_text())
    net=None
    if arm!='old':
        from stage import source
        net=source(sc,arm)/'net'
    d=Temporal(sc,net,model)
    assert cfg['validation_probes']==128
    probes=np.random.default_rng(cfg['probe_seed']).choice(d.n,cfg['probes']+128,replace=False)[-128:]
    rows=[r for r in read(M/f'cpu_{arm}_{sc}.csv') if r['method']=='same']
    result=dict(scene=sc,arm=arm)
    checks=0;edges_saved=0
    for category,items in [('click',[(int(r['seed']),r) for r in rows]),('probe',[(int(s),None) for s in probes])]:
        stats=Counter()
        for s,record in items:
            # Read existing mode-3 metadata independently of mode 10.
            same=d.click(s,'same')
            z=d.trace()
            if record:
                assert fnv(same[0])==int(record['hash'])
                assert same[2]==int(record['reads'])
            base=z['first_n'];inter=z['first_admitted'];k=z['effective_views']
            broad=int(d.stats[s,0]);u=float(d.stats[s,1])
            if z['second']:branch='relay'
            elif k<3:branch='unsupported'
            elif broad>3*base and 16*broad>d.n:branch='overlarge'
            elif base==1 and u<.75:branch='singleton'
            else:
                assert 1<=inter<=base
                score=inter/(base+max(inter,broad)-inter)
                if score==.5:stats['boundary']+=1
                if broad<inter:stats['clamped']+=1
                branch='high' if score>=.5 else 'low'
            if branch in ('unsupported','overlarge','singleton'):assert inter==0
            expected='adaptive' if branch in ('relay','high') else 'same'
            adaptive=d.click(s,'adaptive');at=d.trace()
            ref=adaptive if expected=='adaptive' else same
            ids,ends,reads=d.click(s,'scale')
            assert np.array_equal(ids,ref[0]) and np.array_equal(ends,ref[1])
            assert reads==ref[2] and d.trace()==(at if expected=='adaptive' else z)
            if expected=='same':
                assert np.array_equal(ids,same[0])
                assert reads==same[2]
                edges_saved+=adaptive[2]-reads
            checks+=1
            stats[branch]+=1;stats['n']+=1;stats[expected+'_branch']+=1
        result[category]=dict(stats)
    assert not len(d.click(-1,'scale')[0])
    result.update(checked=checks,reads_saved=edges_saved)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    source=[(sc,arm) for arm in ARMS for sc in SCENES]
    if args.partial:source=[(sc,a)for sc,a in source if (M/f'cpu_{a}_{sc}.csv').is_file()]
    boundary=boundary_tests()
    details=[one(sc,arm)for sc,arm in source]
    total={}
    for key in ('click','probe'):
        total[key]=dict(sum((Counter(row[key]) for row in details),Counter()))
    total['networks']=len(details)
    print(total,flush=True)
    f=M/('temporal_scale_check_partial.json' if args.partial else 'temporal_scale_check.json')
    f.with_suffix('.tmp').write_text(json.dumps(dict(summary=total,boundary=boundary,networks=details),indent=2)+'\n')
    os.replace(f.with_suffix('.tmp'),f)
if __name__=='__main__':main()
