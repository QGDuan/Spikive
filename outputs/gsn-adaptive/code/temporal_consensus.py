"""Check the consensus ablation independently against uncompressed activations.

Reference routing uses the archived Relay binary. Validation computes all dense
view votes via accumulate.cpp and uses full incoming histories. Outputs are
separate from the earlier checks and all released deployment weights.
"""
import argparse
from collections import defaultdict
import json
import numpy as np
from temporal import ROOT,SCENES,Temporal,OLD,LAB
from temporal_benchmark import read,fnv
from temporal_budget import vote_impl
import relay_engine as relay

def dense(d,seed,route,initial,p,q):
    graph=d.remote if route else d.graph
    row=graph[2:d.n+3];edges=graph[d.n+3:]
    valid=(p>=13770)&(100*p>=53*q)
    known=valid.copy()
    if not route:
        base=np.array(sorted(initial))
        valid[base]=(q[base]<27540)|(100*p[base]>=d.model[1,base].astype('i4')*q[base])
    ids=[seed];ends=[1];out={seed};disabled=set()
    traces=defaultdict(list)
    reads=checked=delayed=start=0
    while start<len(ids):
        stop=len(ids);tick=len(ends)
        for sender in ids[start:stop]:
            reads+=int(row[sender+1]-row[sender])
            for code in edges[row[sender]:row[sender+1]]:
                j=int(code)>>12
                if j in out or j in disabled:continue
                traces[j].append((tick,int(code)&4095))
                m=int(d.model[0,j])
                if sum(w for t,w in traces[j] if t>=tick-m)<4095:continue
                checked+=int(route or j not in initial or d.model[1,j]>0)
                if not valid[j]:
                    disabled.add(j)
                    continue
                delayed+=int(sum(w for t,w in traces[j] if t==tick)<4095)
                ids.append(j);out.add(j)
        start=stop
        if len(ids)>stop:ends.append(len(ids))
    extras=out-initial
    if extras:assert known[list(extras)].all()
    return ids,ends,reads,checked,delayed,len(disabled),int(known.sum()),len(extras)

def one(sc,arm,vote):
    if arm=='old':
        net=model=None
        relay.OUT=OLD;relay.LAB=LAB
        fname='temporal_cpu.csv'
    else:
        from stage import source
        net=source(sc,arm)/'net'
        model=ROOT/f'models/{sc}_{arm}_temporal.bin'
        relay.OUT=relay.LAB=net
        fname=f'cpu_{arm}_{sc}.csv'
    d=Temporal(sc,net,model)
    r=relay.Relay(sc)
    rows=read(ROOT/'metrics'/fname)
    old={(a['direction'],a['idx'],a['click'],a['method']):a
         for a in rows if a['scene']==sc and a['method']!='relay'}
    count=relay_count=0;examples=[]
    for key,a in old.items():
        if a['method']!='adaptive':continue
        seed=int(a['seed'])
        prior={}
        for mode in ('adaptive','guarded','same','short','three','carry','stop','window'):
            ref=old[(*key[:3],mode)]
            pts,front,reads=d.click(seed,mode)
            assert fnv(pts)==int(ref['hash']) and int(ref['n'])==len(pts)
            assert int(ref['reads'])==reads and int(ref['waves'])==len(front)
            prior[mode]=(pts,front,reads,d.trace())
        r.click(seed)
        second=bool(r.meta[0]);original=set(map(int,r.core.ids[:r.local_n]))
        core_reads=int(np.diff(r.core.row)[list(original)].sum())
        p=np.zeros(d.n,'i4');q=p.copy();vote(d.buf,seed,p.ctypes.data,q.ctypes.data)
        ids,ends,reads=d.click(seed,'consensus');z=d.trace()
        pyids,pyends,pyreads,checked,delay,block,teacher,extra=dense(d,seed,second,original,p,q)
        assert z['second']==int(second) and z['first_n']==r.local_n
        if second:
            relay_count+=1
            pts,front,cost,tr=prior['adaptive']
            assert np.array_equal(pts,ids) and np.array_equal(front,ends)
            assert reads==cost and tr==z
        assert reads==core_reads+pyreads
        assert np.array_equal(ids,pyids) and np.array_equal(ends,pyends)
        assert checked==z['checked'] and delay==z['delayed'] and block==z['blocked']
        if ((sc,arm,a['idx']) in (('horse','old','1'),('truck','control','5'))
            and a['direction']=='A' and a['click']=='0'):
            examples.append(dict(seed=seed,teacher=teacher,initial=r.local_n,
               adaptive=len(prior['adaptive'][0]),guarded=len(prior['guarded'][0]),
               consensus=len(ids),new_agreeing=extra,delayed=delay,rejected=block))
        count+=1
    print(sc,arm,count,relay_count,examples,flush=True)
    return dict(scene=sc,arm=arm,routes_checked=count,relay=relay_count,local=count-relay_count,
                previous_method_checks=8*count,examples=examples)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--all-arms',action='store_true')
    args=ap.parse_args()
    vote=vote_impl()
    tests=[(s,'old') for s in SCENES]
    tests+=[(sc,arm) for sc in SCENES for arm in ('control','guided')] if args.all_arms else [('truck','control')]
    checks=[one(sc,arm,vote) for sc,arm in tests]
    summary={k:sum(r[k] for r in checks) for k in ('routes_checked','relay','local','previous_method_checks')}
    assert sum(r['routes_checked'] for r in checks if r['arm']=='old')==401
    print(summary,flush=True)
    name='temporal_consensus_full.json' if args.all_arms else 'temporal_consensus_check.json'
    (ROOT/'metrics'/name).write_text(json.dumps(dict(summary=summary,checks=checks),indent=2)+'\n')
